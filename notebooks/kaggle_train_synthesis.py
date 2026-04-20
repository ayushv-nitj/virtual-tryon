"""
SYNTHESIS MODULE TRAINING ON KAGGLE
Owner: Muskan
Train U-Net Generator + PatchGAN Discriminator (Pix2Pix style)

SETUP INSTRUCTIONS:
1. Create new Kaggle notebook
2. Add VITON-HD dataset (marquis03/high-resolution-viton-zalando-dataset)
3. Enable GPU (T4 or P100)
4. Copy this code into the notebook
5. Run all cells
"""

# ============================================================
# STEP 1: INSTALL DEPENDENCIES
# ============================================================
print("Step 1: Installing dependencies...")

import subprocess
import sys

# Install required packages
try:
    import torch
    print(f"PyTorch {torch.__version__} already installed")
except:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "torch", "torchvision"])
    import torch

print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
print("✅ Dependencies installed\n")


# ============================================================
# STEP 2: DEFINE MODEL ARCHITECTURE
# ============================================================
print("Step 2: Defining model architecture...")

import torch.nn as nn
import torch.nn.functional as F

IMAGE_H = 256
IMAGE_W = 192


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class UNetGenerator(nn.Module):
    """U-Net Generator (Pix2Pix style)."""
    def __init__(self, in_ch: int = 10, out_ch: int = 3):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        # Encoder
        self.enc1 = DoubleConv(in_ch, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        # Decoder
        self.up4  = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3  = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.out  = nn.Sequential(
            nn.Conv2d(64, out_ch, 1),
            nn.Tanh()
        )
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


class PatchGANDiscriminator(nn.Module):
    """70×70 PatchGAN Discriminator."""
    def __init__(self, in_ch: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, padding=1),
        )
    
    def forward(self, x):
        return self.net(x)

print("✅ Model architecture defined\n")


# ============================================================
# STEP 3: PREPARE DATASET
# ============================================================
print("Step 3: Preparing dataset...")

import os
import numpy as np
import cv2
import json
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Check dataset path
dataset_path = '/kaggle/input/datasets/marquis03/high-resolution-viton-zalando-dataset'
if not os.path.exists(dataset_path):
    print("❌ ERROR: VITON-HD dataset not found!")
    print("Please add the dataset: marquis03/high-resolution-viton-zalando-dataset")
    sys.exit(1)

print(f"Dataset found at: {dataset_path}")


class VITONSynthesisDataset(Dataset):
    """Dataset for training synthesis module."""
    
    def __init__(self, data_root: str, split: str = 'train', max_samples: int = None):
        self.data_root = data_root
        self.split = split
        
        # Load pairs
        pairs_file = os.path.join(data_root, f'{split}_pairs.txt')
        with open(pairs_file, 'r') as f:
            self.pairs = [line.strip().split() for line in f.readlines()]
        
        if max_samples:
            self.pairs = self.pairs[:max_samples]
        
        print(f"Loaded {len(self.pairs)} {split} pairs")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        person_name, garment_name = self.pairs[idx]
        
        # Load person image (ground truth)
        person_path = os.path.join(self.data_root, self.split, 'image', person_name)
        person = self._load_image(person_path)
        
        # Load warped cloth (use garment as proxy)
        garment_path = os.path.join(self.data_root, self.split, 'cloth', garment_name)
        warped_cloth = self._load_image(garment_path)
        
        # Load pose map
        keypoints_path = os.path.join(self.data_root, self.split, 'openpose_json',
                                     person_name.replace('.jpg', '_keypoints.json'))
        pose_map = self._load_pose_map(keypoints_path)
        
        # Load body mask
        mask_path = os.path.join(self.data_root, self.split, 'image-parse-v3',
                                person_name.replace('.jpg', '.png'))
        body_mask = self._load_body_mask(mask_path)
        
        # Ground truth: the person image
        gt_tryon = person.copy()
        
        return {
            'person': person,
            'warped_cloth': warped_cloth,
            'pose_map': pose_map,
            'body_mask': body_mask,
            'gt_tryon': gt_tryon
        }
    
    def _load_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path)
        if img is None:
            return np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
        img = cv2.resize(img, (IMAGE_W, IMAGE_H))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    def _load_pose_map(self, path: str) -> np.ndarray:
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            pose_map = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
            
            if not data['people']:
                return pose_map
            
            keypoints = np.array(data['people'][0]['pose_keypoints_2d'])
            keypoints = keypoints.reshape(-1, 3)[:17]
            
            # Scale to our image size
            keypoints[:, 0] *= IMAGE_W / 768
            keypoints[:, 1] *= IMAGE_H / 1024
            
            # Draw keypoints
            for kpt in keypoints:
                x, y, conf = int(kpt[0]), int(kpt[1]), kpt[2]
                if conf > 0.5 and 0 <= x < IMAGE_W and 0 <= y < IMAGE_H:
                    cv2.circle(pose_map, (x, y), 4, (255, 255, 255), -1)
            
            return pose_map
        except:
            return np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
    
    def _load_body_mask(self, path: str) -> np.ndarray:
        try:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
            
            mask = cv2.resize(mask, (IMAGE_W, IMAGE_H))
            body_mask = (mask > 0).astype(np.uint8)
            return body_mask
        except:
            return np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)


def collate_fn(batch):
    person = torch.stack([torch.from_numpy(item['person']).float() for item in batch])
    warped_cloth = torch.stack([torch.from_numpy(item['warped_cloth']).float() for item in batch])
    pose_map = torch.stack([torch.from_numpy(item['pose_map']).float() for item in batch])
    body_mask = torch.stack([torch.from_numpy(item['body_mask']).float() for item in batch])
    gt_tryon = torch.stack([torch.from_numpy(item['gt_tryon']).float() for item in batch])
    
    return {
        'person': person.permute(0, 3, 1, 2),
        'warped_cloth': warped_cloth.permute(0, 3, 1, 2),
        'pose_map': pose_map.permute(0, 3, 1, 2),
        'body_mask': body_mask.unsqueeze(1),
        'gt_tryon': gt_tryon.permute(0, 3, 1, 2)
    }

print("✅ Dataset classes defined\n")


# ============================================================
# STEP 4: TRAINING LOOP
# ============================================================
print("Step 4: Setting up training...")

import torch.optim as optim

# Hyperparameters
BATCH_SIZE = 4  # Smaller batch for synthesis (memory intensive)
EPOCHS = 25
LEARNING_RATE = 2e-4
LAMBDA_L1 = 100
MAX_TRAIN_SAMPLES = 3000  # Use subset for faster training

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on: {device}")

# Models
generator = UNetGenerator(in_ch=10, out_ch=3).to(device)
discriminator = PatchGANDiscriminator(in_ch=6).to(device)

# Optimizers
g_optimizer = optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
d_optimizer = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))

# Data
train_dataset = VITONSynthesisDataset(dataset_path, 'train', max_samples=MAX_TRAIN_SAMPLES)
val_dataset = VITONSynthesisDataset(dataset_path, 'test', max_samples=300)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                         shuffle=True, collate_fn=collate_fn, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                       shuffle=False, collate_fn=collate_fn, num_workers=2)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}\n")


def train_epoch(generator, discriminator, dataloader, 
                g_optimizer, d_optimizer, device, lambda_l1=100):
    generator.train()
    discriminator.train()
    
    total_g_loss = 0.0
    total_d_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        person = batch['person'].to(device)
        warped_cloth = batch['warped_cloth'].to(device)
        pose_map = batch['pose_map'].to(device)
        body_mask = batch['body_mask'].to(device)
        gt_tryon = batch['gt_tryon'].to(device)
        
        # Normalize to [-1, 1]
        person = (person / 127.5) - 1.0
        warped_cloth = (warped_cloth / 127.5) - 1.0
        pose_map = (pose_map / 127.5) - 1.0
        gt_tryon = (gt_tryon / 127.5) - 1.0
        
        # Build 10-channel input
        x = torch.cat([person, warped_cloth, pose_map, body_mask], dim=1)
        
        # ===== Train Discriminator =====
        d_optimizer.zero_grad()
        
        # Generate fake image
        fake_tryon = generator(x)
        
        # Real loss
        real_input = torch.cat([person, gt_tryon], dim=1)
        d_real = discriminator(real_input)
        d_real_loss = nn.BCEWithLogitsLoss()(d_real, torch.ones_like(d_real))
        
        # Fake loss
        fake_input = torch.cat([person, fake_tryon.detach()], dim=1)
        d_fake = discriminator(fake_input)
        d_fake_loss = nn.BCEWithLogitsLoss()(d_fake, torch.zeros_like(d_fake))
        
        # Total discriminator loss
        d_loss = (d_real_loss + d_fake_loss) * 0.5
        d_loss.backward()
        d_optimizer.step()
        
        # ===== Train Generator =====
        g_optimizer.zero_grad()
        
        # Generate fake image
        fake_tryon = generator(x)
        
        # Adversarial loss
        fake_input = torch.cat([person, fake_tryon], dim=1)
        d_fake = discriminator(fake_input)
        g_adv_loss = nn.BCEWithLogitsLoss()(d_fake, torch.ones_like(d_fake))
        
        # L1 loss
        g_l1_loss = nn.L1Loss()(fake_tryon, gt_tryon)
        
        # Total generator loss
        g_loss = g_adv_loss + lambda_l1 * g_l1_loss
        g_loss.backward()
        g_optimizer.step()
        
        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()
        
        pbar.set_postfix({
            'g_loss': f'{g_loss.item():.4f}',
            'd_loss': f'{d_loss.item():.4f}'
        })
    
    return total_g_loss / len(dataloader), total_d_loss / len(dataloader)


def validate(generator, dataloader, device):
    generator.eval()
    total_l1_loss = 0.0
    
    with torch.no_grad():
        for batch in dataloader:
            person = batch['person'].to(device)
            warped_cloth = batch['warped_cloth'].to(device)
            pose_map = batch['pose_map'].to(device)
            body_mask = batch['body_mask'].to(device)
            gt_tryon = batch['gt_tryon'].to(device)
            
            # Normalize
            person = (person / 127.5) - 1.0
            warped_cloth = (warped_cloth / 127.5) - 1.0
            pose_map = (pose_map / 127.5) - 1.0
            gt_tryon = (gt_tryon / 127.5) - 1.0
            
            # Build input
            x = torch.cat([person, warped_cloth, pose_map, body_mask], dim=1)
            
            # Generate
            fake_tryon = generator(x)
            
            # L1 loss
            l1_loss = nn.L1Loss()(fake_tryon, gt_tryon)
            total_l1_loss += l1_loss.item()
    
    return total_l1_loss / len(dataloader)

print("✅ Training setup complete\n")


# ============================================================
# STEP 5: TRAIN THE MODEL
# ============================================================
print("Step 5: Starting training...\n")

best_val_loss = float('inf')
save_dir = '/kaggle/working'

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    
    # Train
    g_loss, d_loss = train_epoch(generator, discriminator, train_loader,
                                 g_optimizer, d_optimizer, device, LAMBDA_L1)
    
    # Validate
    val_loss = validate(generator, val_loader, device)
    
    print(f"G_Loss: {g_loss:.4f} | D_Loss: {d_loss:.4f} | Val_L1: {val_loss:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(generator.state_dict(), os.path.join(save_dir, 'generator_best.pth'))
        print(f"✅ Saved best generator (val_loss: {val_loss:.4f})")
    
    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save(generator.state_dict(),
                  os.path.join(save_dir, f'generator_epoch_{epoch+1}.pth'))

print("\n" + "="*50)
print("🎉 SYNTHESIS TRAINING COMPLETE!")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Model saved to: {save_dir}/generator_best.pth")
print("="*50)
print("\nNext steps:")
print("1. Download generator_best.pth from the Output tab")
print("2. Place it in weights/synthesis/generator_best.pth in your local project")
print("3. Test the complete pipeline with all trained weights")
print("4. Create the frontend application")
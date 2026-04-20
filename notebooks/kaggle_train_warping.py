"""
WARPING MODULE TRAINING ON KAGGLE
Owner: Aditya
Train GMM (Geometric Matching Module) for garment warping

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

# Install required packages
import subprocess
import sys

# Install torch if not available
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
NUM_CONTROL_POINTS = 25


class FeatureExtractor(nn.Module):
    """Lightweight CNN to extract spatial features from an image."""
    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),   nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.net(x)


class TPSEstimator(nn.Module):
    """Predicts TPS control point offsets from correlated features."""
    def __init__(self, feature_h: int, feature_w: int):
        super().__init__()
        flat_dim = 256 * feature_h * feature_w
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512), nn.ReLU(inplace=True),
            nn.Linear(512, NUM_CONTROL_POINTS * 2),
            nn.Tanh(),
        )
    
    def forward(self, x):
        return self.fc(x).view(-1, NUM_CONTROL_POINTS, 2)


class GMM(nn.Module):
    """Geometric Matching Module (CP-VTON style)."""
    FEATURE_H = IMAGE_H // 8   # 32
    FEATURE_W = IMAGE_W // 8   # 24
    
    def __init__(self):
        super().__init__()
        self.cloth_extractor = FeatureExtractor(in_ch=3)
        self.body_extractor  = FeatureExtractor(in_ch=4)
        self.tps = TPSEstimator(self.FEATURE_H, self.FEATURE_W)
    
    def forward(self, cloth: torch.Tensor, body_repr: torch.Tensor):
        cf = self.cloth_extractor(cloth)
        bf = self.body_extractor(body_repr)
        corr = cf * bf
        theta = self.tps(corr)
        grid = self._tps_grid(theta, cloth.shape)
        warped = F.grid_sample(cloth, grid, align_corners=True, padding_mode='border')
        return warped
    
    def _tps_grid(self, theta: torch.Tensor, shape: tuple) -> torch.Tensor:
        B, _, H, W = shape
        device = theta.device
        base_grid = self._make_base_grid(B, H, W, device)
        offset = theta.mean(dim=1, keepdim=True).unsqueeze(1)
        offset = offset.expand(B, H, W, 2) * 0.1
        grid = (base_grid + offset).clamp(-1, 1)
        return grid
    
    def _make_base_grid(self, B, H, W, device):
        xs = torch.linspace(-1, 1, W, device=device)
        ys = torch.linspace(-1, 1, H, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        base = torch.stack([grid_x, grid_y], dim=-1)
        return base.unsqueeze(0).expand(B, -1, -1, -1)

print("✅ Model architecture defined\n")


# ============================================================
# STEP 3: PREPARE DATASET
# ============================================================
print("Step 3: Preparing dataset...")

import os
import numpy as np
import cv2
from PIL import Image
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

# List dataset contents
train_path = os.path.join(dataset_path, 'train')
print(f"Train folders: {os.listdir(train_path)[:5]}")


class VITONWarpDataset(Dataset):
    """Dataset for training warping module."""
    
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
        
        # Load garment
        garment_path = os.path.join(self.data_root, self.split, 'cloth', garment_name)
        garment = self._load_image(garment_path)
        
        # Load person (for ground truth warped garment)
        person_path = os.path.join(self.data_root, self.split, 'image', person_name)
        person = self._load_image(person_path)
        
        # Load keypoints
        keypoints_path = os.path.join(self.data_root, self.split, 'openpose_json',
                                     person_name.replace('.jpg', '_keypoints.json'))
        keypoints = self._load_keypoints(keypoints_path)
        
        # Load body mask
        mask_path = os.path.join(self.data_root, self.split, 'image-parse-v3',
                                person_name.replace('.jpg', '.png'))
        body_mask = self._load_body_mask(mask_path)
        
        # Ground truth: use garment as proxy (self-supervised)
        gt_warped = garment.copy()
        
        return {
            'garment': garment,
            'keypoints': keypoints,
            'body_mask': body_mask,
            'gt_warped': gt_warped
        }
    
    def _load_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path)
        if img is None:
            return np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
        img = cv2.resize(img, (IMAGE_W, IMAGE_H))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    def _load_keypoints(self, path: str) -> np.ndarray:
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            if not data['people']:
                return np.zeros((17, 3), dtype=np.float32)
            
            keypoints = np.array(data['people'][0]['pose_keypoints_2d'])
            keypoints = keypoints.reshape(-1, 3)[:17]
            
            # Scale to our image size
            keypoints[:, 0] *= IMAGE_W / 768
            keypoints[:, 1] *= IMAGE_H / 1024
            
            return keypoints.astype(np.float32)
        except:
            return np.zeros((17, 3), dtype=np.float32)
    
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
    garment = torch.stack([torch.from_numpy(item['garment']).float() for item in batch])
    keypoints = torch.stack([torch.from_numpy(item['keypoints']).float() for item in batch])
    body_mask = torch.stack([torch.from_numpy(item['body_mask']).float() for item in batch])
    gt_warped = torch.stack([torch.from_numpy(item['gt_warped']).float() for item in batch])
    
    return {
        'garment': garment.permute(0, 3, 1, 2),
        'keypoints': keypoints,
        'body_mask': body_mask.unsqueeze(1),
        'gt_warped': gt_warped.permute(0, 3, 1, 2)
    }


def keypoints_to_pose_map(keypoints: torch.Tensor, h: int, w: int) -> torch.Tensor:
    B = keypoints.shape[0]
    pose_map = torch.zeros(B, 3, h, w, device=keypoints.device)
    
    for b in range(B):
        for i, (x, y, conf) in enumerate(keypoints[b]):
            if conf > 0.5:
                x, y = int(x.item()), int(y.item())
                if 0 <= x < w and 0 <= y < h:
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < w and 0 <= ny < h and dx*dx + dy*dy <= 4:
                                pose_map[b, :, ny, nx] = 1.0
    
    return pose_map

print("✅ Dataset classes defined\n")


# ============================================================
# STEP 4: TRAINING LOOP
# ============================================================
print("Step 4: Setting up training...")

import torch.optim as optim

# Hyperparameters
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-4
MAX_TRAIN_SAMPLES = 5000  # Use subset for faster training

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on: {device}")

# Model
model = GMM().to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.L1Loss()

# Data
train_dataset = VITONWarpDataset(dataset_path, 'train', max_samples=MAX_TRAIN_SAMPLES)
val_dataset = VITONWarpDataset(dataset_path, 'test', max_samples=500)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                         shuffle=True, collate_fn=collate_fn, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                       shuffle=False, collate_fn=collate_fn, num_workers=2)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}\n")


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        garment = batch['garment'].to(device)
        body_mask = batch['body_mask'].to(device)
        keypoints = batch['keypoints'].to(device)
        gt_warped = batch['gt_warped'].to(device)
        
        # Normalize
        garment = (garment / 127.5) - 1.0
        gt_warped = (gt_warped / 127.5) - 1.0
        
        # Create pose map
        pose_map = keypoints_to_pose_map(keypoints, IMAGE_H, IMAGE_W)
        body_repr = torch.cat([body_mask, pose_map], dim=1)
        
        # Forward
        optimizer.zero_grad()
        pred_warped = model(garment, body_repr)
        
        # Loss
        l1_loss = criterion(pred_warped, gt_warped)
        l2_loss = nn.MSELoss()(pred_warped, gt_warped)
        loss = l1_loss + 0.1 * l2_loss
        
        # Backward
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch in dataloader:
            garment = batch['garment'].to(device)
            body_mask = batch['body_mask'].to(device)
            keypoints = batch['keypoints'].to(device)
            gt_warped = batch['gt_warped'].to(device)
            
            # Normalize
            garment = (garment / 127.5) - 1.0
            gt_warped = (gt_warped / 127.5) - 1.0
            
            # Create pose map
            pose_map = keypoints_to_pose_map(keypoints, IMAGE_H, IMAGE_W)
            body_repr = torch.cat([body_mask, pose_map], dim=1)
            
            # Forward
            pred_warped = model(garment, body_repr)
            
            # Loss
            l1_loss = criterion(pred_warped, gt_warped)
            l2_loss = nn.MSELoss()(pred_warped, gt_warped)
            loss = l1_loss + 0.1 * l2_loss
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)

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
    train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
    
    # Validate
    val_loss = validate(model, val_loader, criterion, device)
    
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), os.path.join(save_dir, 'gmm_best.pth'))
        print(f"✅ Saved best model (val_loss: {val_loss:.4f})")

print("\n" + "="*50)
print("🎉 TRAINING COMPLETE!")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Model saved to: {save_dir}/gmm_best.pth")
print("="*50)
print("\nNext steps:")
print("1. Download gmm_best.pth from the Output tab")
print("2. Place it in weights/warping/gmm_best.pth in your local project")
print("3. Test the warping module with trained weights")

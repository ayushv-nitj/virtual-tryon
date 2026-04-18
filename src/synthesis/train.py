import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import json
from tqdm import tqdm
import argparse
from src.synthesis.synthesize import UNetGenerator, PatchGANDiscriminator
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# SYNTHESIS MODULE TRAINING
# Owner: Muskan
# Trains U-Net Generator + PatchGAN Discriminator (Pix2Pix style)
# ============================================================


class VITONSynthesisDataset(Dataset):
    """
    Dataset for training synthesis module.
    Requires: person images, warped garments, pose maps, body masks, and ground truth try-on results.
    """
    
    def __init__(self, data_root: str, split: str = 'train'):
        self.data_root = data_root
        self.split = split
        
        # Load pairs
        pairs_file = os.path.join(data_root, f'{split}_pairs.txt')
        with open(pairs_file, 'r') as f:
            self.pairs = [line.strip().split() for line in f.readlines()]
        
        print(f"Loaded {len(self.pairs)} {split} pairs")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        person_name, garment_name = self.pairs[idx]
        
        # Load person image
        person_path = os.path.join(self.data_root, self.split, 'image', person_name)
        person = self._load_image(person_path)
        
        # Load warped cloth (from warping module output or ground truth)
        # For training, we use the actual garment as a proxy for warped cloth
        garment_path = os.path.join(self.data_root, self.split, 'cloth', garment_name)
        warped_cloth = self._load_image(garment_path)
        
        # Load pose keypoints and create pose map
        keypoints_path = os.path.join(self.data_root, self.split, 'openpose_json',
                                     person_name.replace('.jpg', '_keypoints.json'))
        pose_map = self._load_pose_map(keypoints_path)
        
        # Load body mask
        mask_path = os.path.join(self.data_root, self.split, 'image-parse-v3',
                                person_name.replace('.jpg', '.png'))
        body_mask = self._load_body_mask(mask_path)
        
        # Ground truth: the actual try-on result
        # In VITON dataset, this is the person wearing the garment
        gt_tryon = person.copy()  # For self-supervised training
        
        return {
            'person': person,
            'warped_cloth': warped_cloth,
            'pose_map': pose_map,
            'body_mask': body_mask,
            'gt_tryon': gt_tryon
        }
    
    def _load_image(self, path: str) -> np.ndarray:
        """Load and resize image to (H,W,3) RGB uint8."""
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        img = cv2.resize(img, (IMAGE_W, IMAGE_H))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    def _load_pose_map(self, path: str) -> np.ndarray:
        """Load keypoints and render as pose map."""
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            pose_map = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
            
            if not data['people']:
                return pose_map
            
            # Get keypoints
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
            
        except (FileNotFoundError, KeyError, IndexError):
            return np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
    
    def _load_body_mask(self, path: str) -> np.ndarray:
        """Load body mask from segmentation ground truth."""
        try:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
            
            mask = cv2.resize(mask, (IMAGE_W, IMAGE_H))
            body_mask = (mask > 0).astype(np.uint8)
            return body_mask
            
        except FileNotFoundError:
            return np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)


def collate_fn(batch):
    """Custom collate function for DataLoader."""
    person = torch.stack([torch.from_numpy(item['person']).float() for item in batch])
    warped_cloth = torch.stack([torch.from_numpy(item['warped_cloth']).float() for item in batch])
    pose_map = torch.stack([torch.from_numpy(item['pose_map']).float() for item in batch])
    body_mask = torch.stack([torch.from_numpy(item['body_mask']).float() for item in batch])
    gt_tryon = torch.stack([torch.from_numpy(item['gt_tryon']).float() for item in batch])
    
    return {
        'person': person.permute(0, 3, 1, 2),           # (B, 3, H, W)
        'warped_cloth': warped_cloth.permute(0, 3, 1, 2),  # (B, 3, H, W)
        'pose_map': pose_map.permute(0, 3, 1, 2),       # (B, 3, H, W)
        'body_mask': body_mask.unsqueeze(1),            # (B, 1, H, W)
        'gt_tryon': gt_tryon.permute(0, 3, 1, 2)        # (B, 3, H, W)
    }


def train_epoch(generator, discriminator, dataloader, 
                g_optimizer, d_optimizer, device, lambda_l1=100):
    """Train for one epoch using adversarial + L1 loss."""
    generator.train()
    discriminator.train()
    
    total_g_loss = 0.0
    total_d_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Move to device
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
    """Validate the generator."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True,
                       help='Path to VITON dataset root')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--lambda_l1', type=float, default=100)
    parser.add_argument('--save_dir', type=str, default='weights/synthesis')
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Models
    generator = UNetGenerator(in_ch=10, out_ch=3).to(device)
    discriminator = PatchGANDiscriminator(in_ch=6).to(device)
    
    # Optimizers
    g_optimizer = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    
    # Data
    train_dataset = VITONSynthesisDataset(args.data_root, 'train')
    val_dataset = VITONSynthesisDataset(args.data_root, 'test')
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                             shuffle=True, collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                           shuffle=False, collate_fn=collate_fn, num_workers=2)
    
    # Training loop
    best_val_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        g_loss, d_loss = train_epoch(generator, discriminator, train_loader,
                                     g_optimizer, d_optimizer, device, args.lambda_l1)
        
        # Validate
        val_loss = validate(generator, val_loader, device)
        
        print(f"G_Loss: {g_loss:.4f} | D_Loss: {d_loss:.4f} | Val_L1: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(generator.state_dict(),
                      os.path.join(args.save_dir, 'generator_best.pth'))
            print(f"Saved best generator (val_loss: {val_loss:.4f})")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(generator.state_dict(),
                      os.path.join(args.save_dir, f'generator_epoch_{epoch+1}.pth'))
            torch.save(discriminator.state_dict(),
                      os.path.join(args.save_dir, f'discriminator_epoch_{epoch+1}.pth'))


if __name__ == "__main__":
    main()
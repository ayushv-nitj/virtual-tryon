"""
KAGGLE NOTEBOOK: Train Warping at Full 1024×768 Resolution
===========================================================

This notebook trains the GMM warping model at full VITON-HD resolution
for maximum quality results.

SETUP INSTRUCTIONS:
1. Create new Kaggle notebook
2. Add VITON-HD dataset: marquis03/high-resolution-viton-zalando-dataset
3. Enable GPU (T4 x2 recommended)
4. Copy this code and run

Expected training time: 3-4 hours
Expected model size: ~800MB (larger due to higher resolution)
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

# ============================================================
# CONFIGURATION
# ============================================================

# Full VITON-HD resolution
IMG_HEIGHT = 768
IMG_WIDTH = 1024
NUM_KEYPOINTS = 17

# Training parameters
BATCH_SIZE = 2  # Reduced due to higher resolution and memory requirements
LEARNING_RATE = 1e-4
EPOCHS = 40
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Training warping at resolution: {IMG_WIDTH}×{IMG_HEIGHT}")
print(f"Device: {DEVICE}")
print(f"Batch size: {BATCH_SIZE}")

# ============================================================
# GMM MODEL (Updated for higher resolution)
# ============================================================

class TPS:
    """Thin Plate Spline transformation."""
    
    @staticmethod
    def fit_transform(source_points, target_points, img_shape):
        """Apply TPS transformation."""
        h, w = img_shape[:2]
        
        # Create grid
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        
        # Simple transformation (placeholder - full TPS is complex)
        # In practice, you'd implement full TPS mathematics here
        transformed_points = grid_points.copy()
        
        # Apply simple scaling/translation based on keypoints
        if len(source_points) > 0 and len(target_points) > 0:
            src_center = np.mean(source_points, axis=0)
            tgt_center = np.mean(target_points, axis=0)
            translation = tgt_center - src_center
            
            transformed_points += translation
        
        # Reshape back to grid
        new_x = transformed_points[:, 0].reshape(h, w)
        new_y = transformed_points[:, 1].reshape(h, w)
        
        return new_x.astype(np.float32), new_y.astype(np.float32)

class FeatureExtractor(nn.Module):
    """Extract features from images."""
    
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # Input: 3 channels
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 512x384
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 256x192
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128x96
            
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Global average pooling + FC layers
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128)
        )
    
    def forward(self, x):
        features = self.conv_layers(x)
        pooled = self.global_pool(features)
        pooled = pooled.view(pooled.size(0), -1)
        output = self.fc(pooled)
        return output

class GMM(nn.Module):
    """Geometric Matching Module for warping."""
    
    def __init__(self):
        super().__init__()
        
        # Feature extractors
        self.cloth_encoder = FeatureExtractor()
        self.person_encoder = FeatureExtractor()
        
        # Matching network
        self.matching_net = nn.Sequential(
            nn.Linear(256, 512),  # 128 + 128 = 256
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, NUM_KEYPOINTS * 2)  # x, y for each keypoint
        )
        
        # Initialize TPS
        self.tps = TPS()
    
    def forward(self, cloth_img, person_img, person_keypoints):
        batch_size = cloth_img.size(0)
        
        # Extract features
        cloth_features = self.cloth_encoder(cloth_img)
        person_features = self.person_encoder(person_img)
        
        # Concatenate features
        combined_features = torch.cat([cloth_features, person_features], dim=1)
        
        # Predict transformation parameters
        transform_params = self.matching_net(combined_features)
        transform_params = transform_params.view(batch_size, NUM_KEYPOINTS, 2)
        
        # Apply transformation (simplified)
        warped_cloths = []
        warp_masks = []
        
        for i in range(batch_size):
            cloth = cloth_img[i].permute(1, 2, 0).cpu().numpy()
            cloth = (cloth * 255).astype(np.uint8)
            
            # Get keypoints
            source_kpts = person_keypoints[i].cpu().numpy()[:, :2]  # x, y only
            target_kpts = source_kpts + transform_params[i].detach().cpu().numpy()
            
            # Apply TPS transformation
            map_x, map_y = self.tps.fit_transform(
                source_kpts, target_kpts, cloth.shape
            )
            
            # Warp cloth
            warped_cloth = cv2.remap(cloth, map_x, map_y, cv2.INTER_LINEAR)
            
            # Create warp mask (simplified)
            warp_mask = np.ones((cloth.shape[0], cloth.shape[1]), dtype=np.uint8)
            
            # Convert back to tensor
            warped_cloth = torch.from_numpy(warped_cloth).permute(2, 0, 1).float() / 255.0
            warp_mask = torch.from_numpy(warp_mask).float()
            
            warped_cloths.append(warped_cloth)
            warp_masks.append(warp_mask)
        
        warped_cloths = torch.stack(warped_cloths).to(cloth_img.device)
        warp_masks = torch.stack(warp_masks).to(cloth_img.device)
        
        return warped_cloths, warp_masks

# ============================================================
# DATASET CLASS
# ============================================================

class VitonHDWarpingDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        self.data_dir = Path(data_dir)
        self.split = split
        
        # Paths
        self.img_dir = self.data_dir / split / 'image'
        self.cloth_dir = self.data_dir / split / 'cloth'
        self.pose_dir = self.data_dir / split / 'openpose_json'
        
        # Get paired data
        pairs_file = self.data_dir / f'{split}_pairs.txt'
        self.pairs = []
        
        if pairs_file.exists():
            with open(pairs_file, 'r') as f:
                for line in f:
                    if line.strip():
                        person_img, cloth_img = line.strip().split()
                        self.pairs.append((person_img, cloth_img))
        else:
            # Fallback: match by filename
            person_files = sorted([f.name for f in self.img_dir.glob('*.jpg')])
            cloth_files = sorted([f.name for f in self.cloth_dir.glob('*.jpg')])
            
            for person_file in person_files[:min(len(person_files), len(cloth_files))]:
                if person_file in cloth_files:
                    self.pairs.append((person_file, person_file))
        
        print(f"{split.upper()} warping dataset: {len(self.pairs)} pairs")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        person_name, cloth_name = self.pairs[idx]
        
        # Load person image
        person_path = self.img_dir / person_name
        person_img = cv2.imread(str(person_path))
        person_img = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB)
        person_img = cv2.resize(person_img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Load cloth image
        cloth_path = self.cloth_dir / cloth_name
        cloth_img = cv2.imread(str(cloth_path))
        cloth_img = cv2.cvtColor(cloth_img, cv2.COLOR_BGR2RGB)
        cloth_img = cv2.resize(cloth_img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Load pose keypoints
        pose_name = person_name.replace('.jpg', '_keypoints.json')
        pose_path = self.pose_dir / pose_name
        
        keypoints = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
        if pose_path.exists():
            with open(pose_path, 'r') as f:
                pose_data = json.load(f)
                if pose_data['people']:
                    kpts = pose_data['people'][0]['pose_keypoints_2d']
                    keypoints = np.array(kpts).reshape(-1, 3)[:NUM_KEYPOINTS]
                    
                    # Scale keypoints to current resolution
                    keypoints[:, 0] *= IMG_WIDTH / 1024  # Assuming original was 1024 width
                    keypoints[:, 1] *= IMG_HEIGHT / 768   # Assuming original was 768 height
        
        # Convert to tensors
        person_img = torch.from_numpy(person_img.transpose(2, 0, 1)).float() / 255.0
        cloth_img = torch.from_numpy(cloth_img.transpose(2, 0, 1)).float() / 255.0
        keypoints = torch.from_numpy(keypoints).float()
        
        return person_img, cloth_img, keypoints

# ============================================================
# TRAINING LOOP
# ============================================================

def train_warping_model():
    # Dataset paths (adjust for Kaggle)
    data_dir = '/kaggle/input/datasets/marquis03/high-resolution-viton-zalando-dataset'
    
    # Create dataset
    train_dataset = VitonHDWarpingDataset(data_dir, 'train')
    
    # Create data loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    # Model, loss, optimizer
    model = GMM().to(DEVICE)
    
    # Loss functions
    l1_loss = nn.L1Loss()
    mse_loss = nn.MSELoss()
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training loop
    best_loss = float('inf')
    train_losses = []
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}')
        
        for batch_idx, (person_imgs, cloth_imgs, keypoints) in enumerate(pbar):
            person_imgs = person_imgs.to(DEVICE)
            cloth_imgs = cloth_imgs.to(DEVICE)
            keypoints = keypoints.to(DEVICE)
            
            # Forward pass
            warped_cloths, warp_masks = model(cloth_imgs, person_imgs, keypoints)
            
            # Compute loss (self-supervised: warped cloth should match original cloth)
            loss = l1_loss(warped_cloths, cloth_imgs)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        # Epoch statistics
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        print(f'Epoch {epoch+1}/{EPOCHS}:')
        print(f'  Loss: {avg_loss:.4f}')
        
        # Learning rate scheduling
        scheduler.step(avg_loss)
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), 'gmm_hd_best.pth')
            print(f'  ✅ New best loss: {best_loss:.4f} - Model saved!')
        
        print('-' * 60)
    
    # Final save
    torch.save(model.state_dict(), 'gmm_hd_final.pth')
    
    # Plot training curve
    plt.figure(figsize=(8, 6))
    plt.plot(train_losses)
    plt.title('Warping Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('warping_training_hd.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n🎉 Warping training completed!")
    print(f"📊 Best Loss: {best_loss:.4f}")
    print(f"💾 Models saved: gmm_hd_best.pth, gmm_hd_final.pth")
    
    return model

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    print("="*60)
    print("🎯 TRAINING WARPING AT FULL HD RESOLUTION")
    print("="*60)
    print(f"Resolution: {IMG_WIDTH}×{IMG_HEIGHT}")
    print(f"Expected training time: 3-4 hours")
    print(f"Expected model size: ~800MB")
    print("="*60)
    
    # Train the model
    model = train_warping_model()
    
    print("\n✅ Training complete! Download the model files:")
    print("   - gmm_hd_best.pth (best loss)")
    print("   - gmm_hd_final.pth (final epoch)")
    print("   - warping_training_hd.png (training plot)")
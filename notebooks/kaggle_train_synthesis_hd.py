"""
KAGGLE NOTEBOOK: Train Synthesis at Full 1024×768 Resolution
============================================================

This notebook trains the synthesis model at full VITON-HD resolution
for maximum quality results.

SETUP INSTRUCTIONS:
1. Create new Kaggle notebook
2. Add VITON-HD dataset: marquis03/high-resolution-viton-zalando-dataset
3. Enable GPU (T4 x2 recommended)
4. Copy this code and run

Expected training time: 4-5 hours
Expected model size: ~600MB (larger due to higher resolution)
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

# Training parameters
BATCH_SIZE = 2  # Reduced due to higher resolution
LEARNING_RATE = 2e-4
EPOCHS = 35
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Training synthesis at resolution: {IMG_WIDTH}×{IMG_HEIGHT}")
print(f"Device: {DEVICE}")
print(f"Batch size: {BATCH_SIZE}")

# ============================================================
# GENERATOR MODEL (U-Net style, updated for higher resolution)
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)

class Generator(nn.Module):
    """U-Net Generator for synthesis."""
    
    def __init__(self, in_channels=9, out_channels=3):  # person + cloth + pose = 9 channels
        super().__init__()
        
        # Encoder (downsampling)
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        self.enc5 = DoubleConv(512, 1024)
        self.pool5 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(1024, 2048)
        
        # Decoder (upsampling)
        self.up5 = nn.ConvTranspose2d(2048, 1024, 2, stride=2)
        self.dec5 = DoubleConv(2048, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        # Final output
        self.final = nn.Sequential(
            nn.Conv2d(64, out_channels, 1),
            nn.Tanh()
        )
    
    def forward(self, x):
        # Encoder with skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        e5 = self.enc5(self.pool4(e4))
        
        # Bottleneck
        b = self.bottleneck(self.pool5(e5))
        
        # Decoder with skip connections
        d5 = self.dec5(torch.cat([self.up5(b), e5], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.final(d1)

# ============================================================
# DISCRIMINATOR MODEL (PatchGAN, updated for higher resolution)
# ============================================================

class Discriminator(nn.Module):
    """PatchGAN Discriminator."""
    
    def __init__(self, in_channels=6):  # real/fake image + condition = 6 channels
        super().__init__()
        
        def discriminator_block(in_filters, out_filters, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1)
        )
    
    def forward(self, img, condition):
        img_input = torch.cat([img, condition], dim=1)
        return self.model(img_input)

# ============================================================
# DATASET CLASS
# ============================================================

class VitonHDSynthesisDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        self.data_dir = Path(data_dir)
        self.split = split
        
        # Paths
        self.img_dir = self.data_dir / split / 'image'
        self.cloth_dir = self.data_dir / split / 'cloth'
        self.pose_dir = self.data_dir / split / 'openpose_img'
        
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
        
        print(f"{split.upper()} synthesis dataset: {len(self.pairs)} pairs")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        person_name, cloth_name = self.pairs[idx]
        
        # Load person image (target)
        person_path = self.img_dir / person_name
        person_img = cv2.imread(str(person_path))
        person_img = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB)
        person_img = cv2.resize(person_img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Load cloth image
        cloth_path = self.cloth_dir / cloth_name
        cloth_img = cv2.imread(str(cloth_path))
        cloth_img = cv2.cvtColor(cloth_img, cv2.COLOR_BGR2RGB)
        cloth_img = cv2.resize(cloth_img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Load pose image
        pose_name = person_name.replace('.jpg', '_rendered.png')
        pose_path = self.pose_dir / pose_name
        
        if pose_path.exists():
            pose_img = cv2.imread(str(pose_path))
            pose_img = cv2.cvtColor(pose_img, cv2.COLOR_BGR2RGB)
            pose_img = cv2.resize(pose_img, (IMG_WIDTH, IMG_HEIGHT))
        else:
            # Create dummy pose map
            pose_img = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
        
        # Convert to tensors and normalize to [-1, 1]
        person_img = torch.from_numpy(person_img.transpose(2, 0, 1)).float() / 127.5 - 1.0
        cloth_img = torch.from_numpy(cloth_img.transpose(2, 0, 1)).float() / 127.5 - 1.0
        pose_img = torch.from_numpy(pose_img.transpose(2, 0, 1)).float() / 127.5 - 1.0
        
        # Combine inputs (person + cloth + pose = 9 channels)
        input_tensor = torch.cat([person_img, cloth_img, pose_img], dim=0)
        
        return input_tensor, person_img

# ============================================================
# LOSS FUNCTIONS
# ============================================================

class GANLoss(nn.Module):
    """GAN Loss."""
    
    def __init__(self, use_lsgan=True):
        super().__init__()
        if use_lsgan:
            self.loss = nn.MSELoss()
        else:
            self.loss = nn.BCEWithLogitsLoss()
        self.use_lsgan = use_lsgan
    
    def forward(self, prediction, target_is_real):
        if self.use_lsgan:
            target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        else:
            target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        
        return self.loss(prediction, target)

# ============================================================
# TRAINING LOOP
# ============================================================

def train_synthesis_model():
    # Dataset paths (adjust for Kaggle)
    data_dir = '/kaggle/input/datasets/marquis03/high-resolution-viton-zalando-dataset'
    
    # Create dataset
    train_dataset = VitonHDSynthesisDataset(data_dir, 'train')
    
    # Create data loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    # Models
    generator = Generator().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    
    # Loss functions
    gan_loss = GANLoss().to(DEVICE)
    l1_loss = nn.L1Loss()
    
    # Optimizers
    g_optimizer = optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    
    # Schedulers
    g_scheduler = optim.lr_scheduler.ReduceLROnPlateau(g_optimizer, patience=5, factor=0.5)
    d_scheduler = optim.lr_scheduler.ReduceLROnPlateau(d_optimizer, patience=5, factor=0.5)
    
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # Training loop
    best_g_loss = float('inf')
    g_losses = []
    d_losses = []
    
    for epoch in range(EPOCHS):
        generator.train()
        discriminator.train()
        
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            batch_size = inputs.size(0)
            
            # ============================================================
            # Train Discriminator
            # ============================================================
            
            d_optimizer.zero_grad()
            
            # Real images
            real_pred = discriminator(targets, inputs[:, :3])  # Use person image as condition
            d_real_loss = gan_loss(real_pred, True)
            
            # Fake images
            fake_images = generator(inputs)
            fake_pred = discriminator(fake_images.detach(), inputs[:, :3])
            d_fake_loss = gan_loss(fake_pred, False)
            
            # Total discriminator loss
            d_loss = (d_real_loss + d_fake_loss) * 0.5
            d_loss.backward()
            d_optimizer.step()
            
            # ============================================================
            # Train Generator
            # ============================================================
            
            g_optimizer.zero_grad()
            
            # Generate fake images
            fake_images = generator(inputs)
            
            # Adversarial loss
            fake_pred = discriminator(fake_images, inputs[:, :3])
            g_gan_loss = gan_loss(fake_pred, True)
            
            # L1 loss
            g_l1_loss = l1_loss(fake_images, targets) * 100  # L1 weight
            
            # Total generator loss
            g_loss = g_gan_loss + g_l1_loss
            g_loss.backward()
            g_optimizer.step()
            
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'G_Loss': f'{g_loss.item():.4f}',
                'D_Loss': f'{d_loss.item():.4f}'
            })
        
        # Epoch statistics
        avg_g_loss = epoch_g_loss / len(train_loader)
        avg_d_loss = epoch_d_loss / len(train_loader)
        
        g_losses.append(avg_g_loss)
        d_losses.append(avg_d_loss)
        
        print(f'Epoch {epoch+1}/{EPOCHS}:')
        print(f'  Generator Loss: {avg_g_loss:.4f}')
        print(f'  Discriminator Loss: {avg_d_loss:.4f}')
        
        # Learning rate scheduling
        g_scheduler.step(avg_g_loss)
        d_scheduler.step(avg_d_loss)
        
        # Save best model
        if avg_g_loss < best_g_loss:
            best_g_loss = avg_g_loss
            torch.save(generator.state_dict(), 'generator_hd_best.pth')
            torch.save(discriminator.state_dict(), 'discriminator_hd_best.pth')
            print(f'  ✅ New best G loss: {best_g_loss:.4f} - Models saved!')
        
        print('-' * 60)
    
    # Final save
    torch.save(generator.state_dict(), 'generator_hd_final.pth')
    torch.save(discriminator.state_dict(), 'discriminator_hd_final.pth')
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(g_losses, label='Generator')
    plt.plot(d_losses, label='Discriminator')
    plt.title('Training Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(g_losses)
    plt.title('Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.tight_layout()
    plt.savefig('synthesis_training_hd.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n🎉 Synthesis training completed!")
    print(f"📊 Best Generator Loss: {best_g_loss:.4f}")
    print(f"💾 Models saved: generator_hd_best.pth, discriminator_hd_best.pth")
    
    return generator, discriminator

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    print("="*60)
    print("🎯 TRAINING SYNTHESIS AT FULL HD RESOLUTION")
    print("="*60)
    print(f"Resolution: {IMG_WIDTH}×{IMG_HEIGHT}")
    print(f"Expected training time: 4-5 hours")
    print(f"Expected model size: ~600MB")
    print("="*60)
    
    # Train the models
    generator, discriminator = train_synthesis_model()
    
    print("\n✅ Training complete! Download the model files:")
    print("   - generator_hd_best.pth (best loss)")
    print("   - discriminator_hd_best.pth (best loss)")
    print("   - generator_hd_final.pth (final epoch)")
    print("   - discriminator_hd_final.pth (final epoch)")
    print("   - synthesis_training_hd.png (training plots)")
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from PIL import Image
import json
from tqdm import tqdm
import argparse
from src.warping.warp import GMM
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# WARPING MODULE TRAINING
# Owner: Aditya
# Trains GMM (Geometric Matching Module) for garment warping
# ============================================================


class VITONWarpDataset(Dataset):
    """
    Dataset for training warping module.
    Requires: person images, garment images, keypoints, and ground truth warped garments.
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
        
        # Load garment image  
        garment_path = os.path.join(self.data_root, self.split, 'cloth', garment_name)
        garment = self._load_image(garment_path)
        
        # Load keypoints
        keypoints_path = os.path.join(self.data_root, self.split, 'openpose_json', 
                                     person_name.replace('.jpg', '_keypoints.json'))
        keypoints = self._load_keypoints(keypoints_path)
        
        # Load body mask (from segmentation ground truth)
        mask_path = os.path.join(self.data_root, self.split, 'image-parse-v3', 
                                person_name.replace('.jpg', '.png'))
        body_mask = self._load_body_mask(mask_path)
        
        # Ground truth: warped garment (for supervised training)
        # In real VITON dataset, this would be the actual try-on result
        # For now, we'll use the original garment as a proxy
        gt_warped = garment.copy()
        
        return {
            'person': person,
            'garment': garment, 
            'keypoints': keypoints,
            'body_mask': body_mask,
            'gt_warped': gt_warped
        }
    
    def _load_image(self, path: str) -> np.ndarray:
        """Load and resize image to (H,W,3) RGB uint8."""
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        img = cv2.resize(img, (IMAGE_W, IMAGE_H))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    def _load_keypoints(self, path: str) -> np.ndarray:
        """Load COCO keypoints from OpenPose JSON."""
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            if not data['people']:
                # No person detected, return zeros
                return np.zeros((17, 3), dtype=np.float32)
            
            # Take first person
            keypoints = np.array(data['people'][0]['pose_keypoints_2d'])
            keypoints = keypoints.reshape(-1, 3)[:17]  # First 17 COCO keypoints
            
            # Scale to our image size
            keypoints[:, 0] *= IMAGE_W / 768  # Assuming original is 768 wide
            keypoints[:, 1] *= IMAGE_H / 1024  # Assuming original is 1024 tall
            
            return keypoints.astype(np.float32)
            
        except (FileNotFoundError, KeyError, IndexError):
            return np.zeros((17, 3), dtype=np.float32)
    
    def _load_body_mask(self, path: str) -> np.ndarray:
        """Load body mask from segmentation ground truth."""
        try:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
            
            mask = cv2.resize(mask, (IMAGE_W, IMAGE_H))
            # Convert parse map to binary body mask (non-background pixels)
            body_mask = (mask > 0).astype(np.uint8)
            return body_mask
            
        except FileNotFoundError:
            return np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)


def collate_fn(batch):
    """Custom collate function for DataLoader."""
    person = torch.stack([torch.from_numpy(item['person']).float() for item in batch])
    garment = torch.stack([torch.from_numpy(item['garment']).float() for item in batch])
    keypoints = torch.stack([torch.from_numpy(item['keypoints']).float() for item in batch])
    body_mask = torch.stack([torch.from_numpy(item['body_mask']).float() for item in batch])
    gt_warped = torch.stack([torch.from_numpy(item['gt_warped']).float() for item in batch])
    
    return {
        'person': person.permute(0, 3, 1, 2),      # (B, 3, H, W)
        'garment': garment.permute(0, 3, 1, 2),    # (B, 3, H, W)
        'keypoints': keypoints,                     # (B, 17, 3)
        'body_mask': body_mask.unsqueeze(1),       # (B, 1, H, W)
        'gt_warped': gt_warped.permute(0, 3, 1, 2) # (B, 3, H, W)
    }


def keypoints_to_pose_map(keypoints: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Convert keypoints to pose heatmap."""
    B = keypoints.shape[0]
    pose_map = torch.zeros(B, 3, h, w, device=keypoints.device)
    
    for b in range(B):
        for i, (x, y, conf) in enumerate(keypoints[b]):
            if conf > 0.5:
                x, y = int(x.item()), int(y.item())
                if 0 <= x < w and 0 <= y < h:
                    # Create small circle around keypoint
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < w and 0 <= ny < h and dx*dx + dy*dy <= 4:
                                pose_map[b, :, ny, nx] = 1.0
    
    return pose_map


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Move to device
        garment = batch['garment'].to(device)
        body_mask = batch['body_mask'].to(device)
        keypoints = batch['keypoints'].to(device)
        gt_warped = batch['gt_warped'].to(device)
        
        # Normalize to [-1, 1]
        garment = (garment / 127.5) - 1.0
        gt_warped = (gt_warped / 127.5) - 1.0
        
        # Create pose map
        pose_map = keypoints_to_pose_map(keypoints, IMAGE_H, IMAGE_W)
        
        # Concatenate body representation: mask + pose
        body_repr = torch.cat([body_mask, pose_map], dim=1)  # (B, 4, H, W)
        
        # Forward pass
        optimizer.zero_grad()
        pred_warped = model(garment, body_repr)
        
        # Loss: L1 + perceptual (simplified as L2)
        l1_loss = nn.L1Loss()(pred_warped, gt_warped)
        l2_loss = nn.MSELoss()(pred_warped, gt_warped)
        loss = l1_loss + 0.1 * l2_loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validate the model."""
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
            
            # Forward pass
            pred_warped = model(garment, body_repr)
            
            # Loss
            l1_loss = nn.L1Loss()(pred_warped, gt_warped)
            l2_loss = nn.MSELoss()(pred_warped, gt_warped)
            loss = l1_loss + 0.1 * l2_loss
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True, 
                       help='Path to VITON dataset root')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save_dir', type=str, default='weights/warping')
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model
    model = GMM().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()
    
    # Data
    train_dataset = VITONWarpDataset(args.data_root, 'train')
    val_dataset = VITONWarpDataset(args.data_root, 'test')
    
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
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'gmm_best.pth'))
            print(f"Saved best model (val_loss: {val_loss:.4f})")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), 
                      os.path.join(args.save_dir, f'gmm_epoch_{epoch+1}.pth'))


if __name__ == "__main__":
    main()
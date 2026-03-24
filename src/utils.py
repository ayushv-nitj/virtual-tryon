# src/utils.py
import cv2, numpy as np, torch
from config import IMG_SIZE

def load_image(path):
    """Load image as RGB numpy array (H, W, 3)"""
    img = cv2.imread(str(path))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def save_image(img, path):
    """Save RGB numpy array as image file"""
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)

def preprocess(img):
    """Resize + normalise to [-1,1] + convert to CHW tensor"""
    img = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))
    img = img.astype(np.float32) / 127.5 - 1.0
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0)   # (1, C, H, W)

def postprocess(tensor):
    """Convert output tensor back to displayable uint8 image"""
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return img

import torch
import numpy as np
import cv2
import os
import sys

# Add src to path
sys.path.append('.')

from src.pipeline import load_image, save_image
from src.pose.estimator import PoseEstimator
from src.segmentation.segment import Segmenter
from src.warping.warp import GarmentWarper
from src.synthesis.synthesize import Synthesizer
from src.interface_contract import IMAGE_H, IMAGE_W

def debug_modules():
    print(f"Standard Resolution: {IMAGE_W}x{IMAGE_H}")
    
    # Weights paths
    config = {
        'seg_weights': 'weights/segmentation/unet.pth',
        'warp_weights': 'weights/warping/gmm_best.pth',
        'synth_weights': 'weights/synthesis/generator_best.pth',
    }
    
    # Load modules
    pose_est = PoseEstimator()
    seg = Segmenter(config['seg_weights'])
    warp = GarmentWarper(config['warp_weights'])
    synth = Synthesizer(config['synth_weights'])
    
    # Sample paths
    person_path = "data/samples/persons/test_image1.jpg"
    garment_path = "data/samples/garments/000010_1.jpg"
    
    if not os.path.exists(person_path):
        print(f"Error: {person_path} not found")
        return
        
    person = load_image(person_path)
    garment = load_image(garment_path)
    
    os.makedirs("debug_output", exist_ok=True)
    
    # 1. Pose
    print("Running Pose...")
    pose_out = pose_est.predict(person)
    save_image(pose_out['pose_map'], "debug_output/pose_map.jpg")
    print(f"Pose keypoints visibility: {pose_out['keypoints'][:, 2].mean():.2f}")
    
    # 2. Seg
    print("Running Seg...")
    seg_out = seg.predict(person)
    vis_seg = seg.visualise(seg_out['full_seg'])
    # visualise returns BGR, save_image expects RGB
    cv2.imwrite("debug_output/seg_vis.jpg", vis_seg)
    save_image((seg_out['body_mask'] * 255).astype(np.uint8)[:,:,None].repeat(3, axis=2), "debug_output/body_mask.jpg")
    print(f"Body mask sum: {seg_out['body_mask'].sum()}")
    
    # 3. Warp
    print("Running Warp...")
    warp_out = warp.predict(garment, seg_out['body_mask'], pose_out['keypoints'])
    save_image(warp_out['warped_cloth'], "debug_output/warped_cloth.jpg")
    print(f"Warped cloth max: {warp_out['warped_cloth'].max()}")
    
    # 4. Synth
    print("Running Synth...")
    synth_out = synth.predict(person, warp_out['warped_cloth'], pose_out['pose_map'], seg_out['body_mask'])
    save_image(synth_out['try_on_image'], "debug_output/synth_result.jpg")
    
    print("Debug complete. Check debug_output/ folder.")

if __name__ == "__main__":
    debug_modules()

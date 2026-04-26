# Virtual Try-On — src package

"""
Virtual Try-On System
=====================

A complete deep learning pipeline for virtual clothing try-on.

Modules:
    - pose: Pose estimation using MediaPipe
    - segmentation: Body part segmentation using U-Net
    - warping: Garment warping using GMM
    - synthesis: Image synthesis using GAN

Example:
    >>> from src.pipeline import TryOnPipeline
    >>> pipeline = TryOnPipeline(config={
    ...     'seg_weights': 'weights/segmentation/unet.pth',
    ...     'warp_weights': 'weights/warping/gmm_best.pth',
    ...     'synth_weights': 'weights/synthesis/generator_best.pth',
    ... })
    >>> result = pipeline.run('person.jpg', 'garment.jpg')
"""

__version__ = "1.0.0"
__author__ = "Virtual Try-On Team"
__all__ = [
    "TryOnPipeline",
    "PoseEstimator",
    "Segmenter",
    "GarmentWarper",
    "Synthesizer",
]
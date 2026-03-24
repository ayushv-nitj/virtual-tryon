# Save this as verify_install.py and run it
# $ python verify_install.py

import sys
print(f'Python: {sys.version}')

packages = [
    ('torch',          'PyTorch'),
    ('torchvision',    'TorchVision'),
    ('cv2',            'OpenCV'),
    ('mediapipe',      'MediaPipe'),
    ('numpy',          'NumPy'),
    ('PIL',            'Pillow'),
    ('skimage',        'Scikit-Image'),
    ('albumentations', 'Albumentations'),
    ('gradio',         'Gradio'),
    ('matplotlib',     'Matplotlib'),
    ('tqdm',           'TQDM'),
    ('pytest',         'Pytest'),
]

all_ok = True
for module, name in packages:
    try:
        pkg = __import__(module)
        ver = getattr(pkg, '__version__', 'installed')
        print(f'  ✅  {name:<20} {ver}')
    except ImportError:
        print(f'  ❌  {name:<20} NOT FOUND — run pip install {module}')
        all_ok = False

import torch
print(f'\nGPU Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU Name: {torch.cuda.get_device_name(0)}')

print('\n✅ All packages OK!' if all_ok else '\n❌ Some packages missing — see above')

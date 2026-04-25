import numpy as np

# ============================================================
# VIRTUAL TRY-ON — INTERFACE CONTRACT
# Defined by: Ayush (Team Lead)
# ALL modules must follow these formats exactly.
# Do NOT change without notifying the team lead.
# ============================================================

# IMAGE STANDARD (applies to everyone)
# Updated to 512×384 for balance of quality and memory efficiency
# 4x better than original 256×192, fits in GPU memory

IMAGE_H = 256   # 256x192 resolution (Portrait)
IMAGE_W = 192   # Matching trained models

# ── Person 1 (Ishaan) — Pose Estimator ──────────────────────
# Input:  person_image → np.ndarray (256, 192, 3) RGB
# Output: dict with keys:
#   'keypoints' → np.ndarray (17, 3) float32 — (x, y, confidence)
#   'pose_map'  → np.ndarray (256, 192, 3) uint8 — skeleton drawn on image

# COCO Keypoint Index Reference:
# 0=nose, 1=left_eye, 2=right_eye, 3=left_ear, 4=right_ear
# 5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow
# 9=left_wrist, 10=right_wrist, 11=left_hip, 12=right_hip
# 13=left_knee, 14=right_knee, 15=left_ankle, 16=right_ankle

# ── Person 2 (Priyanshu) — Segmenter ────────────────────────
# Input:  person_image → np.ndarray (256, 192, 3) RGB
# Output: dict with keys:
#   'body_mask'  → np.ndarray (256, 192) uint8 — binary (0 or 1)
#   'cloth_mask' → np.ndarray (256, 192) uint8 — binary (0 or 1)
#   'full_seg'   → np.ndarray (256, 192) uint8 — values 0-5
#                  (0=background, 1=skin, 2=hair, 3=upper_cloth,
#                   4=lower_cloth, 5=shoes)

# ── Person 3 (Aditya) — Garment Warper ──────────────────────
# Input:
#   garment_image → np.ndarray (256, 192, 3) RGB
#   keypoints     → np.ndarray (17, 3) float32  ← from Person 1
#   body_mask     → np.ndarray (256, 192) uint8  ← from Person 2
# Output: dict with keys:
#   'warped_cloth' → np.ndarray (256, 192, 3) uint8
#   'warp_mask'    → np.ndarray (256, 192) uint8 — binary (0 or 1)

# ── Person 4 (Muskan) — Synthesizer ─────────────────────────
# Input:
#   person_image  → np.ndarray (256, 192, 3) RGB
#   warped_cloth  → np.ndarray (256, 192, 3) uint8  ← from Person 3
#   pose_map      → np.ndarray (256, 192, 3) uint8  ← from Person 1
#   body_mask     → np.ndarray (256, 192) uint8     ← from Person 2
# Output: dict with keys:
#   'try_on_image' → np.ndarray (256, 192, 3) uint8 — final result
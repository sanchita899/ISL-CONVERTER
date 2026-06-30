import cv2
import numpy as np
import mediapipe as mp
import os
import json
from tqdm import tqdm

# ── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_PATH = 'ISL_Kaggle/isl_dataset'
OUTPUT_PATH  = 'ISL_Data_Kaggle'
SEQUENCES    = 30   # sequences per gesture (we'll duplicate single images into sequences)
FRAMES       = 30   # frames per sequence
GESTURES     = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + list('0123456789')

# ── MEDIAPIPE ────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=True,   # static mode for images
    max_num_hands=1,
    min_detection_confidence=0.5
)

# ── HELPERS ──────────────────────────────────────────────────────────────────
def extract_keypoints_from_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        kp = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark]).flatten()
        kp[2::3] = 0   # zero out z coordinates
        return kp
    return None

# ── CREATE OUTPUT FOLDERS ────────────────────────────────────────────────────
for gesture in GESTURES:
    for seq in range(SEQUENCES):
        os.makedirs(os.path.join(OUTPUT_PATH, gesture, str(seq)), exist_ok=True)

print(f"Processing {len(GESTURES)} gestures from Kaggle ISL dataset...")
print(f"Output: {OUTPUT_PATH}/\n")

# ── EXTRACT ──────────────────────────────────────────────────────────────────
stats = {'processed': 0, 'skipped': 0, 'no_hand': 0}

for gesture in GESTURES:
    gesture_path = os.path.join(DATASET_PATH, gesture)
    if not os.path.exists(gesture_path):
        print(f"WARNING: folder missing for gesture '{gesture}'")
        continue

    # Get all images for this gesture
    images = sorted([
        f for f in os.listdir(gesture_path)
        if f.endswith('.jpg') and not f.startswith('.')
    ])

    if not images:
        print(f"WARNING: no images for gesture '{gesture}'")
        continue

    # Extract landmarks from all images
    valid_keypoints = []
    for img_file in images:
        img_path = os.path.join(gesture_path, img_file)
        kp = extract_keypoints_from_image(img_path)
        if kp is not None:
            valid_keypoints.append(kp)
        else:
            stats['no_hand'] += 1

    if len(valid_keypoints) < SEQUENCES:
        print(f"WARNING: only {len(valid_keypoints)} valid images for '{gesture}' (need {SEQUENCES})")
        # Use what we have, repeat if necessary
        while len(valid_keypoints) < SEQUENCES:
            valid_keypoints.extend(valid_keypoints[:SEQUENCES - len(valid_keypoints)])

    # Build sequences — each sequence is 30 frames
    # Strategy: use 30 slightly different images per sequence for variation
    images_per_seq = len(valid_keypoints) // SEQUENCES

    for seq in range(SEQUENCES):
        start = seq * images_per_seq
        pool  = valid_keypoints[start:start + images_per_seq]
        if not pool:
            pool = valid_keypoints[:images_per_seq]

        # Build 30-frame sequence from pool with small random variation
        for frame in range(FRAMES):
            # Pick a random image from pool and add tiny noise for variation
            base_kp = pool[frame % len(pool)].copy()
            noise   = np.random.normal(0, 0.002, base_kp.shape)
            noise[2::3] = 0   # keep z zeroed
            kp_with_noise = base_kp + noise

            save_path = os.path.join(OUTPUT_PATH, gesture, str(seq), f"{frame}.npy")
            np.save(save_path, kp_with_noise)

        stats['processed'] += 1

    print(f"  '{gesture}': {len(valid_keypoints)} valid images → {SEQUENCES} sequences saved")

hands.close()

# ── SUMMARY ──────────────────────────────────────────────────────────────────
print(f"\n=== EXTRACTION COMPLETE ===")
print(f"Sequences processed : {stats['processed']}")
print(f"Images with no hand : {stats['no_hand']}")
print(f"Total .npy files    : {stats['processed'] * FRAMES}")
print(f"\nNow run: python train_lstm.py")
print(f"(Make sure to update DATA_PATH = 'ISL_Data_Kaggle' in train_lstm.py)")
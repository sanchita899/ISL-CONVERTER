import cv2
import numpy as np
import mediapipe as mp
import os
import time

# ── CONFIG ──────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join('ISL_Data')
GESTURES = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + list('0123456789')  # 35 gestures
SEQUENCES = 30       # sequences per gesture
FRAMES    = 30       # frames per sequence
THRESHOLD = 0.7      # min detection confidence

# ── MEDIAPIPE SETUP ─────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=THRESHOLD,
    min_tracking_confidence=THRESHOLD
)

# ── FOLDER STRUCTURE ────────────────────────────────────────────────────────
for gesture in GESTURES:
    for seq in range(SEQUENCES):
        os.makedirs(os.path.join(DATA_PATH, gesture, str(seq)), exist_ok=True)
print(f"Folders ready: {len(GESTURES)} gestures x {SEQUENCES} sequences")

# ── HELPERS ─────────────────────────────────────────────────────────────────
def extract_keypoints(results):
    """Extract 21 hand landmarks (x, y, z) → flat array of 63 values.
    Returns zeros if no hand detected."""
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        return np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark]).flatten()
    return np.zeros(63)

def draw_landmarks(image, results):
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1)
            )
    return image

def countdown(cap, message, seconds=3):
    """Show a countdown on screen before recording starts."""
    for i in range(seconds, 0, -1):
        ret, frame = cap.read()
        if not ret: continue
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, message, (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(frame, f"Starting in {i}...", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)
        cv2.imshow('ISL Data Collection', frame)
        cv2.waitKey(1000)

# ── MAIN COLLECTION LOOP ────────────────────────────────────────────────────
def collect():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    print("\n=== ISL DATA COLLECTION ===")
    print("Controls: SPACE = next gesture | Q = quit | any key = skip countdown\n")

    for g_idx, gesture in enumerate(GESTURES):
        print(f"\n[{g_idx+1}/{len(GESTURES)}] Gesture: {gesture}")

        # ── Wait screen between gestures ──
        waiting = True
        while waiting:
            ret, frame = cap.read()
            if not ret: continue
            frame = cv2.flip(frame, 1)

            cv2.rectangle(frame, (0, 0), (640, 140), (30, 30, 30), -1)
            cv2.putText(frame, f"Next: '{gesture}'  [{g_idx+1}/{len(GESTURES)}]",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(frame, "Make the sign — press SPACE when ready",
                        (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
            cv2.putText(frame, "Q = quit", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 255), 1)
            cv2.imshow('ISL Data Collection', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '): waiting = False
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                print("Quit by user.")
                return

        # ── Countdown ──
        countdown(cap, f"Recording '{gesture}'")

        # ── Record sequences ──
        for seq in range(SEQUENCES):
            frame_data = []

            for frame_num in range(FRAMES):
                ret, frame = cap.read()
                if not ret: continue

                frame = cv2.flip(frame, 1)
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                rgb.flags.writeable = True

                frame = draw_landmarks(frame, results)
                keypoints = extract_keypoints(results)
                frame_data.append(keypoints)

                # ── HUD ──
                detected = "HAND OK" if results.multi_hand_landmarks else "NO HAND"
                color    = (0, 255, 0) if results.multi_hand_landmarks else (0, 0, 255)
                cv2.rectangle(frame, (0, 0), (640, 80), (20, 20, 20), -1)
                cv2.putText(frame, f"'{gesture}'  Seq {seq+1}/{SEQUENCES}  Frame {frame_num+1}/{FRAMES}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, detected, (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

                # progress bar
                pct = int((frame_num / FRAMES) * 620)
                cv2.rectangle(frame, (0, 460), (620, 480), (50, 50, 50), -1)
                cv2.rectangle(frame, (0, 460), (pct, 480), (0, 200, 100), -1)

                cv2.imshow('ISL Data Collection', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return

            # ── Save sequence ──
            npy_path = os.path.join(DATA_PATH, gesture, str(seq))
            for i, kp in enumerate(frame_data):
                np.save(os.path.join(npy_path, f"{i}.npy"), kp)

            print(f"  Saved seq {seq+1}/{SEQUENCES} for '{gesture}'")
            time.sleep(0.3)  # brief pause between sequences

        print(f"  '{gesture}' complete — {SEQUENCES} sequences saved")

    cap.release()
    cv2.destroyAllWindows()
    print("\n=== COLLECTION COMPLETE ===")
    print(f"Data saved to: {os.path.abspath(DATA_PATH)}")
    print(f"Total files: {len(GESTURES) * SEQUENCES * FRAMES} .npy files")

# ── VERIFY DATA ─────────────────────────────────────────────────────────────
def verify():
    print("\n=== VERIFYING DATA ===")
    missing = []
    for gesture in GESTURES:
        for seq in range(SEQUENCES):
            for frame in range(FRAMES):
                path = os.path.join(DATA_PATH, gesture, str(seq), f"{frame}.npy")
                if not os.path.exists(path):
                    missing.append(path)
    if missing:
        print(f"WARNING: {len(missing)} missing files")
        for m in missing[:10]: print(f"  {m}")
    else:
        print(f"All {len(GESTURES) * SEQUENCES * FRAMES} files present")
    return len(missing) == 0

if __name__ == '__main__':
    collect()
    verify()

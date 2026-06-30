import cv2
import numpy as np
import mediapipe as mp
import json
from tensorflow.keras.models import load_model
from collections import deque
import time

# ── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH      = 'isl_model.keras'
LABEL_PATH      = 'labels.json'
MEAN_PATH       = 'norm_mean.npy'
STD_PATH        = 'norm_std.npy'
FRAMES          = 30
CONFIDENCE_THR  = 0.85  # only accept predictions above this
COOLDOWN_SEC    = 2.0    # seconds between accepted predictions

# ── LOAD MODEL & LABELS ─────────────────────────────────────────────────────
print("Loading model...")
model = load_model(MODEL_PATH)
with open(LABEL_PATH) as f:
    label_map = json.load(f)
labels = [label_map[str(i)] for i in range(len(label_map))]
mean   = np.load(MEAN_PATH)
std    = np.load(STD_PATH)
print(f"Model loaded — {len(labels)} gestures")

# ── MEDIAPIPE ────────────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ── HELPERS ──────────────────────────────────────────────────────────────────
def extract_keypoints(results):
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        return np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark]).flatten()
    return np.zeros(63)

def draw_landmarks(image, results):
    if results.multi_hand_landmarks:
        for hl in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hl, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255,255,255), thickness=1)
            )
    return image

# ── SENTENCE BUILDER ─────────────────────────────────────────────────────────
sentence        = []
last_gesture    = None
last_accept_time = 0

def update_sentence(gesture):
    global last_gesture, last_accept_time, sentence
    now = time.time()
    if gesture == last_gesture:
        return
    if now - last_accept_time < COOLDOWN_SEC:
        return
    sentence.append(gesture)
    if len(sentence) > 20:
        sentence = sentence[-20:]
    last_gesture     = gesture
    last_accept_time = now

# ── MAIN LOOP ────────────────────────────────────────────────────────────────
def run():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    sequence = deque(maxlen=FRAMES)
    pred_gesture    = ""
    pred_confidence = 0.0
    fps_time = time.time()
    fps      = 0

    print("Live inference running. Controls: SPACE=clear sentence | Q=quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True

        frame = draw_landmarks(frame, results)
        kp    = extract_keypoints(results)
        kp[2::3] = 0
        sequence.append(kp)

        hand_detected = results.multi_hand_landmarks is not None

        # ── Run prediction when buffer is full ──
        if len(sequence) == FRAMES and hand_detected:
            seq_arr  = np.array(sequence)                        # (30, 63)
            seq_norm = (seq_arr - mean.squeeze()) / std.squeeze()
            seq_inp  = seq_norm[np.newaxis, ...]                 # (1, 30, 63)
            preds    = model.predict(seq_inp, verbose=0)[0]
            idx      = np.argmax(preds)
            conf     = preds[idx]

            if conf >= CONFIDENCE_THR:
                pred_gesture    = labels[idx]
                pred_confidence = conf
                update_sentence(pred_gesture)

        # ── FPS ──
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / (now - fps_time + 1e-6))
        fps_time = now

        # ── HUD ──────────────────────────────────────────────────────────────
        h, w = frame.shape[:2]

        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 85), (20, 20, 20), -1)

        # Gesture + confidence
        if pred_gesture:
            color = (0, 255, 100) if pred_confidence >= CONFIDENCE_THR else (0, 180, 255)
            cv2.putText(frame, f"{pred_gesture}",
                        (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 3)
            cv2.putText(frame, f"{pred_confidence*100:.1f}%",
                        (80, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # Hand status
        status       = "HAND DETECTED" if hand_detected else "NO HAND"
        status_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.putText(frame, status, (w-200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        cv2.putText(frame, f"FPS: {fps:.0f}", (w-200, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        # Buffer progress bar
        buf_pct = int((len(sequence) / FRAMES) * w)
        cv2.rectangle(frame, (0, 83), (w, 85), (50, 50, 50), -1)
        cv2.rectangle(frame, (0, 83), (buf_pct, 85), (0, 200, 100), -1)

        # Sentence bar at bottom
        cv2.rectangle(frame, (0, h-60), (w, h), (20, 20, 20), -1)
        cv2.putText(frame, "Sentence:", (10, h-35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        sentence_str = ' '.join(sentence)
        cv2.putText(frame, sentence_str[-40:], (110, h-35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "SPACE=clear  Q=quit", (10, h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

        cv2.imshow('ISL Converter — Live', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord(' '):
            sentence.clear()
            last_gesture = None
            print("Sentence cleared")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"\nFinal sentence: {' '.join(sentence)}")

if __name__ == '__main__':
    run()
import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import json
import time
from collections import deque
from tensorflow.keras.models import load_model
from gtts import gTTS
import tempfile
import os

st.set_page_config(page_title="ISL Converter", page_icon="🤟", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    .main { background-color: #0a0e14; }
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .app-header { display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
    .app-icon { width: 48px; height: 48px; border-radius: 12px; background: linear-gradient(135deg, #00D9A3, #00B388); display: flex; align-items: center; justify-content: center; font-size: 24px; }
    .app-title { font-size: 1.9rem; font-weight: 800; color: #fff; letter-spacing: -0.5px; margin: 0; }
    .app-subtitle { font-size: 0.95rem; color: #6b7280; margin: 2px 0 0; }
    .status-chip { display: inline-flex; align-items: center; gap: 6px; background: rgba(0,217,163,0.1); border: 1px solid rgba(0,217,163,0.3); color: #00D9A3; font-size: 0.75rem; font-weight: 600; padding: 4px 12px; border-radius: 100px; margin-top: 10px; }
    .status-dot { width: 6px; height: 6px; border-radius: 50%; background: #00D9A3; }
    .section-label { font-size: 0.78rem; font-weight: 700; color: #6b7280; text-transform: uppercase; letter-spacing: 0.8px; margin: 0 0 12px; }
    .camera-placeholder { background: #11151c; border-radius: 14px; border: 1.5px dashed #2a3140; padding: 80px 20px; text-align: center; }
    .camera-placeholder-icon { font-size: 2.5rem; margin-bottom: 12px; opacity: 0.4; }
    .gesture-card { background: linear-gradient(160deg, #0d2e26, #0a1f1b); border-radius: 16px; border: 1px solid #1a4d3e; padding: 28px 20px; text-align: center; min-height: 180px; display: flex; flex-direction: column; justify-content: center; align-items: center; }
    .gesture-letter { font-size: 4.5rem; font-weight: 800; color: #00D9A3; line-height: 1; text-shadow: 0 0 30px rgba(0,217,163,0.3); }
    .gesture-conf { font-size: 0.85rem; color: #5fbfa3; margin-top: 10px; font-weight: 500; }
    .gesture-waiting { color: #4b5563; font-size: 0.9rem; }
    .gesture-icon-idle { font-size: 2.2rem; opacity: 0.3; }
    .sentence-card { background: #11151c; border-radius: 14px; border: 1px solid #1f2530; padding: 18px 20px; min-height: 56px; display: flex; align-items: center; font-size: 1.3rem; font-weight: 600; color: #fff; letter-spacing: 3px; }
    .sentence-empty { color: #374151; font-weight: 400; letter-spacing: normal; font-size: 0.95rem; }
    .stat-card { background: #11151c; border-radius: 12px; border: 1px solid #1f2530; padding: 14px 16px; text-align: center; }
    .stat-val { font-size: 1.5rem; font-weight: 800; color: #00D9A3; line-height: 1; }
    .stat-label { font-size: 0.7rem; color: #6b7280; margin-top: 6px; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600; }
    .howto-card { background: #11151c; border-radius: 14px; border: 1px solid #1f2530; padding: 18px 20px; }
    .howto-item { display: flex; gap: 10px; align-items: flex-start; margin-bottom: 10px; font-size: 0.85rem; color: #9ca3af; line-height: 1.5; }
    .howto-item:last-child { margin-bottom: 0; }
    .howto-num { background: rgba(0,217,163,0.15); color: #00D9A3; width: 20px; height: 20px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.7rem; font-weight: 700; flex-shrink: 0; margin-top: 1px; }
    .stButton button { background: #1a1f2a !important; color: #fff !important; font-weight: 600 !important; border-radius: 10px !important; border: 1px solid #2a3140 !important; padding: 0.6rem 1rem !important; transition: all 0.15s ease; }
    .stButton button:hover { background: #232936 !important; border-color: #00D9A3 !important; }
    div[data-testid="column"]:nth-child(1) .stButton button { background: #00D9A3 !important; color: #03110d !important; border: none !important; }
    div[data-testid="column"]:nth-child(1) .stButton button:hover { background: #00f0b5 !important; }
    hr { border-color: #1f2530; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_isl_model():
    model = load_model('isl_model.keras')
    with open('labels.json') as f:
        label_map = json.load(f)
    labels = [label_map[str(i)] for i in range(len(label_map))]
    mean = np.load('norm_mean.npy')
    std = np.load('norm_std.npy')
    return model, labels, mean, std

model, labels, mean, std = load_isl_model()

@st.cache_resource
def load_hands():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
    return hands, mp_hands

hands_model, mp_hands = load_hands()
mp_drawing = mp.solutions.drawing_utils

defaults = {'sentence': [], 'sequence': deque(maxlen=30), 'last_gesture': None, 'last_accept_time': 0, 'running': False}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def extract_keypoints(results):
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        kp = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark]).flatten()
        kp[2::3] = 0
        return kp
    return np.zeros(63)

def text_to_speech(text):
    if not text.strip():
        return None
    tts = gTTS(text=text, lang='en', slow=False)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
    tts.save(tmp.name)
    return tmp.name

st.markdown("""
<div class="app-header">
    <div class="app-icon">🤟</div>
    <div>
        <p class="app-title">ISL Converter</p>
        <p class="app-subtitle">Real-time Indian Sign Language to text and speech</p>
    </div>
</div>
<div class="status-chip"><span class="status-dot"></span>Model loaded — 35 gestures, 93% accuracy</div>
<br><br>
""", unsafe_allow_html=True)

col_cam, col_right = st.columns([3, 2], gap="large")

with col_right:
    st.markdown('<p class="section-label">Detected gesture</p>', unsafe_allow_html=True)
    gesture_placeholder = st.empty()
    gesture_placeholder.markdown('<div class="gesture-card"><div class="gesture-icon-idle">✋</div><div class="gesture-waiting" style="margin-top:10px;">Waiting for hand...</div></div>', unsafe_allow_html=True)

    st.markdown('<br><p class="section-label">Sentence</p>', unsafe_allow_html=True)
    sentence_placeholder = st.empty()
    sentence_placeholder.markdown('<div class="sentence-card"><span class="sentence-empty">Signed letters will appear here</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Speak sentence", use_container_width=True):
            sentence_str = ' '.join(st.session_state.sentence)
            if sentence_str:
                audio_path = text_to_speech(sentence_str)
                if audio_path:
                    with open(audio_path, 'rb') as f:
                        st.audio(f.read(), format='audio/mp3')
                    os.unlink(audio_path)
    with btn_col2:
        if st.button("Clear", use_container_width=True):
            st.session_state.sentence = []
            st.session_state.last_gesture = None
            st.rerun()

    st.markdown('<br><p class="section-label">Stats</p>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        fps_box = st.empty()
    with s2:
        conf_box = st.empty()
    with s3:
        count_box = st.empty()

    def update_stats(fps=0, conf=0):
        fps_box.markdown(f'<div class="stat-card"><div class="stat-val">{fps:.0f}</div><div class="stat-label">FPS</div></div>', unsafe_allow_html=True)
        conf_box.markdown(f'<div class="stat-card"><div class="stat-val">{conf:.0f}%</div><div class="stat-label">Confidence</div></div>', unsafe_allow_html=True)
        count_box.markdown(f'<div class="stat-card"><div class="stat-val">{len(st.session_state.sentence)}</div><div class="stat-label">Letters</div></div>', unsafe_allow_html=True)

    update_stats()

    st.markdown('<br><p class="section-label">How to use</p>', unsafe_allow_html=True)
    st.markdown('<div class="howto-card"><div class="howto-item"><div class="howto-num">1</div>Allow webcam access when prompted</div><div class="howto-item"><div class="howto-num">2</div>Hold your hand sign steady for about a second</div><div class="howto-item"><div class="howto-num">3</div>Watch the letter appear and build into a sentence</div><div class="howto-item"><div class="howto-num">4</div>Click speak sentence to hear it read aloud</div></div>', unsafe_allow_html=True)

with col_cam:
    st.markdown('<p class="section-label">Live feed</p>', unsafe_allow_html=True)
    start_col, stop_col = st.columns(2)
    with start_col:
        start_btn = st.button("Start camera", use_container_width=True)
    with stop_col:
        stop_btn = st.button("Stop camera", use_container_width=True)

    if start_btn:
        st.session_state.running = True
    if stop_btn:
        st.session_state.running = False

    frame_placeholder = st.empty()

    if not st.session_state.running:
        frame_placeholder.markdown('<div class="camera-placeholder"><div class="camera-placeholder-icon">📷</div><div style="color:#4b5563; font-size:0.9rem;">Click <b style="color:#00D9A3">Start camera</b> to begin signing</div></div>', unsafe_allow_html=True)

    if st.session_state.running:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        fps_time = time.time()
        fps = 0
        CONFIDENCE_THR = 0.82
        COOLDOWN_SEC = 1.5

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands_model.process(rgb)
            rgb.flags.writeable = True

            if results.multi_hand_landmarks:
                for hl in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS, mp_drawing.DrawingSpec(color=(0, 217, 163), thickness=2, circle_radius=3), mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1))

            kp = extract_keypoints(results)
            st.session_state.sequence.append(kp)

            pred_gesture, pred_conf = "", 0.0
            hand_ok = results.multi_hand_landmarks is not None

            if len(st.session_state.sequence) == 30 and hand_ok:
                seq_arr = np.array(st.session_state.sequence)
                seq_norm = (seq_arr - mean.squeeze()) / std.squeeze()
                preds = model.predict(seq_norm[np.newaxis, ...], verbose=0)[0]
                idx = np.argmax(preds)
                conf = preds[idx]

                if conf >= CONFIDENCE_THR:
                    pred_gesture, pred_conf = labels[idx], conf
                    now = time.time()
                    if (pred_gesture != st.session_state.last_gesture and now - st.session_state.last_accept_time > COOLDOWN_SEC):
                        st.session_state.sentence.append(pred_gesture)
                        st.session_state.sentence = st.session_state.sentence[-20:]
                        st.session_state.last_gesture = pred_gesture
                        st.session_state.last_accept_time = now

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1 / (now - fps_time + 1e-6))
            fps_time = now

            if pred_gesture:
                gesture_placeholder.markdown(f'<div class="gesture-card"><div class="gesture-letter">{pred_gesture}</div><div class="gesture-conf">{pred_conf*100:.1f}% confidence</div></div>', unsafe_allow_html=True)
            else:
                icon = "👋" if hand_ok else "✋"
                msg = "Signing..." if hand_ok else "Show your hand to the camera"
                gesture_placeholder.markdown(f'<div class="gesture-card"><div class="gesture-icon-idle">{icon}</div><div class="gesture-waiting" style="margin-top:10px;">{msg}</div></div>', unsafe_allow_html=True)

            if st.session_state.sentence:
                sentence_placeholder.markdown(f'<div class="sentence-card">{" ".join(st.session_state.sentence)}</div>', unsafe_allow_html=True)
            else:
                sentence_placeholder.markdown('<div class="sentence-card"><span class="sentence-empty">Signed letters will appear here</span></div>', unsafe_allow_html=True)

            update_stats(fps=fps, conf=pred_conf * 100)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        cap.release()
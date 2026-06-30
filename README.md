# ISL Converter — Real-Time Indian Sign Language to Text & Speech

A real-time system that recognizes Indian Sign Language (ISL) hand gestures from a live webcam feed, converts them into text, and reads the resulting sentence aloud.

## Why ISL

Most sign language recognition research and tooling focuses on ASL (American Sign Language). ISL — used by millions of Deaf and hard-of-hearing people in India — has comparatively little open tooling or public datasets. This project is a step toward closing that gap.

## How it works

1. **Landmark extraction** — MediaPipe Hands detects 21 hand landmarks per frame (x, y, z coordinates → 63 features per frame).
2. **Sequence modeling** — 30 consecutive frames (~1 second of motion) are fed into a 3-layer LSTM, which classifies the gesture using temporal context rather than a single static frame.
3. **Text construction** — Recognized letters are appended into a running sentence, with a confidence threshold and cooldown to avoid duplicate or noisy predictions.
4. **Speech output** — The final sentence is converted to audio using gTTS.

## Model performance

- 35 gesture classes (A–Z, 0–9)
- 93%+ accuracy on held-out test data
- Real-time inference at ~24 FPS on CPU — no GPU required

## Architecture

```
Webcam → MediaPipe (21 landmarks × x,y,z) → 30-frame sequence buffer
       → LSTM(128) → BatchNorm → Dropout
       → LSTM(256) → BatchNorm → Dropout
       → LSTM(128) → BatchNorm → Dropout
       → Dense(128) → Dense(64) → Dense(35, softmax)
       → Predicted letter → Sentence builder → gTTS audio
```

## Tech stack

`Python` · `TensorFlow/Keras` · `MediaPipe` · `OpenCV` · `Streamlit` · `gTTS` · `scikit-learn`

## Project structure

```
├── data_collection.py     # Records hand landmark sequences via webcam
├── extract_landmarks.py   # Extracts landmarks from a static image dataset
├── train_lstm.py          # Trains the LSTM classifier
├── inference.py           # Standalone live webcam inference (OpenCV window)
├── app.py                 # Streamlit web app
├── isl_model.keras        # Trained model
├── labels.json            # Class index → gesture label mapping
├── norm_mean.npy          # Normalization stats (mean)
└── norm_std.npy           # Normalization stats (std)
```

## Running locally

```bash
# Clone and set up environment
git clone https://github.com/<your-username>/isl-converter.git
cd isl-converter
python3 -m venv isl_env
source isl_env/bin/activate   # Windows: isl_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Training your own model

```bash
# 1. Collect your own gesture data via webcam
python3 data_collection.py

# 2. Train the LSTM
python3 train_lstm.py

# 3. Test live inference
python3 inference.py
```

## Design decisions

**Why LSTM over a Transformer or CNN?** CNNs process frames independently and lose motion context across time, which is essential for distinguishing visually similar signs. Transformers are well-suited to longer, more complex sequences but are heavier than needed for a fixed 30-frame window — LSTM gives the best accuracy-to-latency tradeoff for real-time CPU inference at this sequence length.

**Why zero out the z-coordinate?** MediaPipe's z-coordinate is an estimated relative depth from a single 2D camera and is noisy. Including it amplified normalization artifacts and degraded live accuracy without improving signal — x and y alone are sufficient to distinguish all 35 gestures.

**Why a confidence threshold and cooldown?** Without them, the model fires a new (often incorrect) prediction every frame. A confidence threshold (0.82) filters out uncertain predictions, and a cooldown (1.5s) prevents the same gesture from being registered multiple times in quick succession.

## Limitations & future work

- Currently supports single-hand static and dynamic letter/digit signs — full ISL also includes two-handed signs and continuous word-level signing, which this model does not yet cover.
- No grammar/word-segmentation layer yet — output is currently letter-by-letter rather than auto-grouped into words.
- Trained on a combination of a public Kaggle ISL image dataset and self-recorded sequences; a larger, more diverse dataset across different hand shapes, skin tones, and lighting conditions would improve real-world robustness.

## Author

Sanchita Yadav — B.Tech, Artificial Intelligence & Machine Learning, IGDTUW
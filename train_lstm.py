import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import json

# ── CONFIG ──────────────────────────────────────────────────────────────────
DATA_PATH  = 'ISL_Data_Kaggle'
MODEL_PATH = 'isl_model.keras'
LABEL_PATH = 'labels.json'
GESTURES   = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + list('0123456789')
SEQUENCES  = 60
FRAMES     = 30
FEATURES   = 63   # 21 landmarks x 3 (x, y, z)

# ── LOAD DATA ────────────────────────────────────────────────────────────────
print("Loading data...")
X, y = [], []
skipped = 0

for gesture in GESTURES:
    for seq in range(SEQUENCES):
        window = []
        valid  = True
        for frame in range(FRAMES):
            path = os.path.join(DATA_PATH, gesture, str(seq), f"{frame}.npy")
            if not os.path.exists(path):
                valid = False
                break
            window.append(np.load(path))
        if valid and len(window) == FRAMES:
            X.append(window)
            y.append(gesture)
        else:
            skipped += 1

X = np.array(X)   # shape: (samples, 30, 63)
X[:, :, 2::3] = 0
print(f"Loaded: {X.shape[0]} sequences  |  Skipped: {skipped}")
print(f"Shape: {X.shape}  |  Gestures: {len(set(y))}")

# ── ENCODE LABELS ────────────────────────────────────────────────────────────
le = LabelEncoder()
y_encoded  = le.fit_transform(y)
y_cat      = to_categorical(y_encoded, num_classes=len(GESTURES))
label_map  = {i: label for i, label in enumerate(le.classes_)}

with open(LABEL_PATH, 'w') as f:
    json.dump(label_map, f)
print(f"Labels saved to {LABEL_PATH}")

# ── TRAIN / VAL / TEST SPLIT ─────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.15, random_state=42, stratify=y_encoded
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42
)
print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")

# ── NORMALIZE ────────────────────────────────────────────────────────────────
mean = X_train.mean(axis=(0, 1), keepdims=True)
std  = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
X_train = (X_train - mean) / std
X_val   = (X_val   - mean) / std
X_test  = (X_test  - mean) / std
np.save('norm_mean.npy', mean)
np.save('norm_std.npy',  std)
print("Normalization stats saved")

# ── MODEL ────────────────────────────────────────────────────────────────────
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(FRAMES, FEATURES)),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(256, return_sequences=True),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(128, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(len(GESTURES), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── CALLBACKS ────────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=15,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=7, min_lr=1e-6, verbose=1),
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy',
                    save_best_only=True, verbose=1)
]

# ── TRAIN ────────────────────────────────────────────────────────────────────
print("\nTraining...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ── EVALUATE ─────────────────────────────────────────────────────────────────
print("\n=== TEST SET EVALUATION ===")
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy : {acc*100:.2f}%")
print(f"Test Loss     : {loss:.4f}")

# per-class accuracy
y_pred     = model.predict(X_test, verbose=0)
y_pred_cls = np.argmax(y_pred, axis=1)
y_true_cls = np.argmax(y_test, axis=1)

print("\nPer-gesture accuracy:")
for i, gesture in enumerate(le.classes_):
    mask     = y_true_cls == i
    if mask.sum() > 0:
        g_acc = (y_pred_cls[mask] == i).mean() * 100
        bar   = "█" * int(g_acc / 5)
        print(f"  {gesture}: {g_acc:5.1f}%  {bar}")

# ── PLOT ─────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['accuracy'],     label='Train')
ax1.plot(history.history['val_accuracy'], label='Val')
ax1.set_title('Accuracy'); ax1.legend(); ax1.set_xlabel('Epoch')

ax2.plot(history.history['loss'],     label='Train')
ax2.plot(history.history['val_loss'], label='Val')
ax2.set_title('Loss'); ax2.legend(); ax2.set_xlabel('Epoch')

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
print("\nTraining curves saved to training_curves.png")
print(f"Model saved to {MODEL_PATH}")
print("\nFiles you need for the next step:")
print("  isl_model.keras  |  labels.json  |  norm_mean.npy  |  norm_std.npy")
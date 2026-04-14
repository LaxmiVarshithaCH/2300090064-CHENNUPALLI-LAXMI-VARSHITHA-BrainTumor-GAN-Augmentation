import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import tensorflow as tf

from dataset import get_splits
from model import build_classifier

# =========================
# SPEED OPTIMIZATION
# =========================
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')

# =========================
# LOAD DATA
# =========================
X_train, X_val, y_train, y_val = get_splits("data/raw/Training")

# =========================
# TF.DATA PIPELINE (FAST)
# =========================
BATCH_SIZE = 8

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_ds = train_ds.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# =========================
# MODEL
# =========================
model = build_classifier()

# =========================
# CALLBACKS (IMPORTANT)
# =========================
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=2,
        verbose=1
    )
]

# =========================
# LOGGING
# =========================
os.makedirs("logs", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

log_path = "logs/classifier_log.csv"

with open(log_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])

# =========================
# TRAIN (FAST VERSION)
# =========================
EPOCHS = 15

print("\n🚀 Training started...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# =========================
# SAVE LOGS
# =========================
for i in range(len(history.history['loss'])):
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            i+1,
            history.history['loss'][i],
            history.history['accuracy'][i],
            history.history['val_loss'][i],
            history.history['val_accuracy'][i]
        ])

# =========================
# SAVE MODEL
# =========================
os.makedirs("models", exist_ok=True)
model.save("models/classifier_baseline.keras")

# =========================
# PLOTS
# =========================
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.title("Accuracy")
plt.legend()

plt.savefig("outputs/plots/classifier_curves.png")
plt.close()

# =========================
# CONFUSION MATRIX
# =========================
print("\n📊 Generating confusion matrix...")

y_pred = np.argmax(model.predict(val_ds), axis=1)

cm = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")

plt.savefig("outputs/plots/confusion_matrix.png")
plt.close()

print("\n✅ Baseline training completed successfully!")
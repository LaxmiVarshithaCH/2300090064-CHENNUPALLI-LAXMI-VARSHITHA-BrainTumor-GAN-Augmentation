import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import tensorflow as tf
import csv
import cv2

from src.classifier.dataset import get_splits
from src.classifier.model import build_classifier
from src.augmentation.generate_synthetic import generate_synthetic, resize_to_classifier
from src.augmentation.gradcam_filter import filter_synthetic, make_gradcam_heatmap
from src.augmentation.combine_dataset import combine_datasets

# =========================
# SETUP
# =========================
np.random.seed(42)
tf.random.set_seed(42)

os.makedirs("logs", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/filtered", exist_ok=True)
os.makedirs("outputs/gradcam", exist_ok=True)

log_path = "logs/augmented_classifier_log.csv"

with open(log_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])

# =========================
# LOAD DATA
# =========================
X_train, X_val, y_train, y_val = get_splits("data/raw/Training")

# =========================
# LOAD GAN
# =========================
ema_generator = tf.keras.models.load_model("models/generator_ema_final.keras")

# =========================
# GENERATE SYNTHETIC
# =========================
X_fake, y_fake = generate_synthetic(ema_generator, num_samples=1500)
X_fake = resize_to_classifier(X_fake)

print("Generated:", X_fake.shape)

# =========================
# LOAD BASELINE
# =========================
baseline_model = tf.keras.models.load_model("models/classifier_baseline.keras")

# =========================
# FILTER SYNTHETIC
# =========================
X_fake_filt, y_fake_filt = filter_synthetic(X_fake, y_fake, baseline_model)

print("Filtered:", X_fake_filt.shape)

if len(X_fake_filt) == 0:
    print("⚠️ No synthetic images passed filter → using original synthetic data")
    X_fake_filt, y_fake_filt = X_fake, y_fake

# Save filtered
np.save("outputs/filtered/X_fake_filtered.npy", X_fake_filt)
np.save("outputs/filtered/y_fake_filtered.npy", y_fake_filt)

# =========================
# FILTER STATS PLOT
# =========================
total = len(X_fake)
filtered = len(X_fake_filt)
removed = total - filtered

plt.figure()
labels = ["Total", "Kept", "Removed"]
values = [total, filtered, removed]

plt.bar(labels, values)
for i, v in enumerate(values):
    plt.text(i, v + 5, str(v), ha='center')

plt.title("Synthetic Data Filtering")
plt.savefig("outputs/plots/filtering_stats.png")
plt.close()

# =========================
# GRADCAM VISUALIZATION
# =========================
for i in range(min(10, len(X_fake_filt))):

    img = X_fake_filt[i].squeeze()
    img_norm = (img - img.min()) / (img.max() + 1e-8)

    heatmap = make_gradcam_heatmap(
        tf.convert_to_tensor(np.expand_dims(X_fake_filt[i], axis=0), dtype=tf.float32),
        baseline_model
    )

    heatmap = cv2.resize(heatmap, (160,160), interpolation=cv2.INTER_LINEAR)

    plt.imshow(img_norm, cmap='gray')
    plt.imshow(heatmap, cmap='jet', alpha=0.4)
    plt.axis('off')

    plt.savefig(f"outputs/gradcam/sample_{i}.png")
    plt.close()

# =========================
# COMBINE DATA
# =========================
X_comb, y_comb = combine_datasets(X_train, y_train, X_fake_filt, y_fake_filt)

print("Combined:", X_comb.shape)

# =========================
# CLASS WEIGHTS
# =========================
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_comb),
    y=y_comb
)
class_weights = dict(enumerate(class_weights))

# =========================
# MODEL
# =========================
model = build_classifier()

# =========================
# DATA PIPELINE
# =========================
BATCH_SIZE = 8

train_ds = tf.data.Dataset.from_tensor_slices((X_comb, y_comb)).shuffle(2000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# =========================
# CALLBACKS
# =========================
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2)
]

# =========================
# TRAIN
# =========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

# =========================
# SAVE LOGS (FAST)
# =========================
with open(log_path, "a", newline="") as f:
    writer = csv.writer(f)
    for i in range(len(history.history['loss'])):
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
model.save("models/classifier_augmented.keras")

# =========================
# EVALUATION
# =========================
baseline = tf.keras.models.load_model("models/classifier_baseline.keras")

y_pred_base = np.argmax(baseline.predict(X_val), axis=1)
y_pred_aug = np.argmax(model.predict(X_val), axis=1)

print("Baseline Acc:", np.mean(y_pred_base == y_val))
print("Augmented Acc:", np.mean(y_pred_aug == y_val))

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_val, y_pred_aug)

plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.savefig("outputs/plots/confusion_matrix_augmented.png")
plt.close()

# =========================
# CURVES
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

plt.savefig("outputs/plots/augmented_classifier_curves.png")
plt.close()

print("🚀 Done")
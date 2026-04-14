import os
import tensorflow as tf

from src.classifier.dataset import get_splits
from src.augmentation.generate_synthetic import generate_synthetic, resize_to_classifier

from src.evaluation.metrics import evaluate_gan
from src.evaluation.visualization import plot_metrics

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
X_fake, _ = generate_synthetic(ema_generator, num_samples=1000)
X_fake = resize_to_classifier(X_fake)

# =========================
# REAL SAMPLES
# =========================
X_real = X_train[:1000]

# =========================
# EVALUATE
# =========================
metrics = evaluate_gan(X_real, X_fake)

print(metrics)

# =========================
# SAVE RESULTS
# =========================
os.makedirs("outputs/reports", exist_ok=True)

with open("outputs/reports/metrics.txt", "w") as f:
    for k, v in metrics.items():
        f.write(f"{k}: {v}\n")

# =========================
# PLOT
# =========================
plot_metrics(metrics)

print("Evaluation completed ✅")
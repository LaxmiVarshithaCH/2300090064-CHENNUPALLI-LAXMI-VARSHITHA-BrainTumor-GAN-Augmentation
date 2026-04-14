import numpy as np
import tensorflow as tf
import cv2

LATENT_DIM = 128
NUM_CLASSES = 4

def generate_synthetic(ema_generator, num_samples=2000):

    synthetic_images = []
    synthetic_labels = []

    for _ in range(num_samples // 32):
        noise = tf.random.normal([32, LATENT_DIM])
        labels = tf.reshape(
            tf.tile(tf.range(NUM_CLASSES), [8]),
            (32,1)
        )
        imgs = ema_generator([noise, labels], training=False)
        imgs = (imgs + 1) / 2.0

        synthetic_images.append(imgs.numpy())
        synthetic_labels.append(labels.numpy())

    synthetic_images = np.vstack(synthetic_images)
    synthetic_labels = np.vstack(synthetic_labels).flatten()

    return synthetic_images, synthetic_labels


def resize_to_classifier(images):
    resized = []

    for img in images:
        img_resized = cv2.resize(img.squeeze(), (160,160))
        resized.append(img_resized[..., np.newaxis])

    return np.array(resized)
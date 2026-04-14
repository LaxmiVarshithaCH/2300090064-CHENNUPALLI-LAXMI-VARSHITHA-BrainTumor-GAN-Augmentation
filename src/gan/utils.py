import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

LATENT_DIM = 128
NUM_CLASSES = 4

def save_generated_images(epoch, generator, ema_generator):
    noise = tf.random.normal([8, LATENT_DIM])
    labels = tf.constant([[i % NUM_CLASSES] for i in range(8)], dtype=tf.int32)

    imgs = ema_generator([noise, labels], training=False)
    imgs = (imgs + 1)/2.0

    fig, axes = plt.subplots(2,4, figsize=(8,4))
    idx = 0
    for i in range(2):
        for j in range(4):
            axes[i,j].imshow(imgs[idx].numpy().squeeze(), cmap='gray')
            axes[i,j].axis('off')
            idx += 1

    os.makedirs("outputs/generated_samples", exist_ok=True)
    plt.savefig(f"outputs/generated_samples/epoch_{epoch}.png")
    plt.close()


def get_real_samples(base_path, generator_fn, n=8):
    samples = []
    for img, _ in generator_fn(base_path):
        samples.append(img)
        if len(samples) == n:
            break
    return (np.array(samples) + 1)/2.0


def save_real_vs_fake(epoch, generator, ema_generator, base_path, generator_fn):
    noise = tf.random.normal([8, LATENT_DIM])
    labels = tf.constant([[i % NUM_CLASSES] for i in range(8)], dtype=tf.int32)

    fake = ema_generator([noise, labels], training=False)
    fake = (fake + 1)/2.0
    real = get_real_samples(base_path, generator_fn, 8)

    fig, axes = plt.subplots(2,8, figsize=(12,4))

    for i in range(8):
        axes[0,i].imshow(real[i].squeeze(), cmap='gray')
        axes[1,i].imshow(fake[i].numpy().squeeze(), cmap='gray')
        axes[0,i].axis('off')
        axes[1,i].axis('off')

    os.makedirs("outputs/real_vs_fake", exist_ok=True)
    plt.savefig(f"outputs/real_vs_fake/epoch_{epoch}.png")
    plt.close()
import tensorflow as tf
import numpy as np
import os
import csv

from dataset import get_dataset, gan_data_generator
from models import build_generator, build_global_discriminator, build_local_discriminator
from utils import save_generated_images, save_real_vs_fake

LATENT_DIM = 128
NUM_CLASSES = 4
EPOCHS = 200
EMA_DECAY = 0.999

dataset = get_dataset("data/raw/Training")

generator = build_generator()
d_global = build_global_discriminator()
d_local = build_local_discriminator()

ema_generator = build_generator()
ema_generator.set_weights(generator.get_weights())

g_opt = tf.keras.optimizers.Adam(1e-4, beta_1=0.5, beta_2=0.9)
d_opt = tf.keras.optimizers.Adam(1e-4, beta_1=0.5, beta_2=0.9)

EPOCHS_TF = tf.constant(EPOCHS, dtype=tf.float32)

def gradient_penalty(discriminator, real, fake, labels):
    batch_size = tf.shape(real)[0]
    alpha = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0)
    interpolated = alpha * real + (1 - alpha) * fake

    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        pred = discriminator([interpolated, labels], training=True)

    grads = tape.gradient(pred, interpolated)
    norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1,2,3]) + 1e-8)

    return tf.reduce_mean((norm - 1.0) ** 2)


@tf.function
def train_step(real_imgs, labels, epoch):

    batch = tf.shape(real_imgs)[0]

    noise_strength = tf.maximum(
        0.02 * (1 - tf.cast(epoch, tf.float32) / EPOCHS_TF),
        0.001
    )

    for _ in range(1):
        noise = tf.random.normal([batch, LATENT_DIM])
        fake_labels = labels

        with tf.GradientTape() as d_tape:
            fake_imgs = generator([noise, fake_labels], training=True)

            real_imgs_noisy = real_imgs + noise_strength * tf.random.normal(tf.shape(real_imgs))
            fake_imgs_noisy = fake_imgs + noise_strength * tf.random.normal(tf.shape(fake_imgs))

            real_g = d_global([real_imgs_noisy, labels], training=True)
            fake_g = d_global([fake_imgs_noisy, fake_labels], training=True)

            real_l = d_local([real_imgs_noisy, labels], training=True)
            fake_l = d_local([fake_imgs_noisy, fake_labels], training=True)

            gp = gradient_penalty(d_global, real_imgs_noisy, fake_imgs_noisy, fake_labels)

            d_loss = (
                tf.reduce_mean(fake_g) - tf.reduce_mean(real_g)
                + tf.reduce_mean(fake_l) - tf.reduce_mean(real_l)
                + 10.0 * gp
            )

        d_grads = d_tape.gradient(
            d_loss,
            d_global.trainable_variables + d_local.trainable_variables
        )

        d_opt.apply_gradients(
            zip(d_grads, d_global.trainable_variables + d_local.trainable_variables)
        )

    noise = tf.random.normal([batch, LATENT_DIM])
    fake_labels = labels

    with tf.GradientTape() as g_tape:
        fake_imgs = generator([noise, fake_labels], training=True)
        fake_imgs_noisy = fake_imgs + noise_strength * tf.random.normal(tf.shape(fake_imgs))

        fake_g = d_global([fake_imgs_noisy, fake_labels], training=True)
        fake_l = d_local([fake_imgs_noisy, fake_labels], training=True)

        g_loss = -tf.reduce_mean(fake_g) - tf.reduce_mean(fake_l)

    g_grads = g_tape.gradient(g_loss, generator.trainable_variables)
    g_opt.apply_gradients(zip(g_grads, generator.trainable_variables))

    return g_loss, d_loss


# LOGGING
os.makedirs("logs", exist_ok=True)
with open("logs/gan_training_log.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "g_loss", "d_loss"])


# TRAIN LOOP
for epoch in range(1, EPOCHS+1):

    g_loss_epoch, d_loss_epoch = [], []

    for real_imgs, labels in dataset.take(100):
        g_loss, d_loss = train_step(real_imgs, labels, epoch)

        for w, ema_w in zip(generator.weights, ema_generator.weights):
            ema_w.assign(EMA_DECAY * ema_w + (1 - EMA_DECAY) * w)

        g_loss_epoch.append(g_loss.numpy())
        d_loss_epoch.append(d_loss.numpy())

    g_mean = np.mean(g_loss_epoch)
    d_mean = np.mean(d_loss_epoch)

    print(f"Epoch {epoch} | G: {g_mean:.4f} | D: {d_mean:.4f}")

    with open("logs/gan_training_log.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, g_mean, d_mean])

    if epoch % 10 == 0:
        save_generated_images(epoch, generator, ema_generator)
        save_real_vs_fake(epoch, generator, ema_generator, "data/raw/Training", gan_data_generator)

    if epoch % 50 == 0:
        generator.save(f"models/generator_epoch_{epoch}.keras")


generator.save("models/generator_final.keras")
ema_generator.save("models/generator_ema_final.keras")
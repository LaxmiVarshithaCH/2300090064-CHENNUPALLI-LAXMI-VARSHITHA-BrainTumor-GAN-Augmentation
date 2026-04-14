import tensorflow as tf
from tensorflow.keras import layers, models

LATENT_DIM = 128
NUM_CLASSES = 4

# Generator
def build_generator():
    noise = layers.Input(shape=(LATENT_DIM,))
    label = layers.Input(shape=(1,), dtype='int32')

    emb = layers.Embedding(NUM_CLASSES, LATENT_DIM)(label)
    emb = layers.Flatten()(emb)

    x = layers.Multiply()([noise, emb])
    x = layers.Dense(4*4*512, use_bias=False)(x)
    x = layers.Reshape((4,4,512))(x)

    for f in [256,128,64]:
        x = layers.UpSampling2D()(x)
        x = layers.Conv2D(f, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)

    out = layers.Conv2DTranspose(1, 4, strides=2, padding='same', activation='tanh')(x)

    return models.Model([noise, label], out)


# Global Discriminator
def build_global_discriminator():
    img = layers.Input((64,64,1))
    label = layers.Input((1,), dtype='int32')

    emb = layers.Embedding(NUM_CLASSES, 64*64)(label)
    emb = layers.Reshape((64,64,1))(emb)

    x = layers.Concatenate()([img, emb])

    for f in [64,128,256]:
        x = layers.Conv2D(f, 4, strides=2, padding='same')(x)
        x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    out = layers.Dense(1)(x)

    return models.Model([img, label], out)


# Local Discriminator
def build_local_discriminator():
    img = layers.Input((64,64,1))
    label = layers.Input((1,), dtype='int32')

    x = layers.Lambda(lambda t: t[:,16:48,16:48,:])(img)

    emb = layers.Embedding(NUM_CLASSES, 32*32)(label)
    emb = layers.Reshape((32,32,1))(emb)

    x = layers.Concatenate()([x, emb])

    for f in [64,128]:
        x = layers.Conv2D(f, 4, strides=2, padding='same')(x)
        x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    out = layers.Dense(1)(x)

    return models.Model([img, label], out)
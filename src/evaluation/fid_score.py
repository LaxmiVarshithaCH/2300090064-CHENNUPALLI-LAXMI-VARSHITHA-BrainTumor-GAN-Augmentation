import numpy as np
import tensorflow as tf
from scipy.linalg import sqrtm

# Inception model
def get_inception_model():
    return tf.keras.applications.InceptionV3(
        include_top=False,
        pooling='avg',
        input_shape=(299,299,3)
    )

def preprocess(images):
    images = tf.image.resize(images, (299,299))
    images = tf.image.grayscale_to_rgb(images)
    return tf.keras.applications.inception_v3.preprocess_input(images)


def get_features(model, images, batch_size=32):
    features = []

    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        batch = preprocess(batch)
        pred = model.predict(batch, verbose=0)
        features.append(pred)

    return np.vstack(features)


def calculate_fid(real_images, fake_images):

    model = get_inception_model()

    real_feat = get_features(model, real_images)
    fake_feat = get_features(model, fake_images)

    mu1, sigma1 = real_feat.mean(axis=0), np.cov(real_feat, rowvar=False)
    mu2, sigma2 = fake_feat.mean(axis=0), np.cov(fake_feat, rowvar=False)

    diff = mu1 - mu2

    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2*covmean)

    return fid
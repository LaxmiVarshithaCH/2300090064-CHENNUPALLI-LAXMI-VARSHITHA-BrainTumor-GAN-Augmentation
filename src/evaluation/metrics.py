import numpy as np
import tensorflow as tf

from src.evaluation.fid_score import calculate_fid, get_features, get_inception_model
from src.evaluation.fs_score import compute_fs_score


def evaluate_gan(real_images, fake_images):
    """
    Computes all GAN evaluation metrics
    """

    # ------------------------
    # FID
    # ------------------------
    fid = calculate_fid(real_images, fake_images)

    # ------------------------
    # FS SCORE
    # ------------------------
    model = get_inception_model()

    real_feat = get_features(model, real_images)
    fake_feat = get_features(model, fake_images)

    fs = compute_fs_score(real_feat, fake_feat)

    return {
        "FID": float(fid),
        "FS": float(fs)
    }
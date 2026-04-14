import numpy as np

def combine_datasets(X_real, y_real, X_fake, y_fake, ratio=0.3):

    n_fake = int(len(X_real) * ratio)

    X_fake = X_fake[:n_fake]
    y_fake = y_fake[:n_fake]

    X_combined = np.concatenate([X_real, X_fake], axis=0)
    y_combined = np.concatenate([y_real, y_fake], axis=0)

    return X_combined, y_combined
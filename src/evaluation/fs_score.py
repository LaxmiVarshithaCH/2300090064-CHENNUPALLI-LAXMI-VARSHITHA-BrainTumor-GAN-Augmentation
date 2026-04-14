import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def compute_fs_score(real_features, fake_features):
    sim = cosine_similarity(real_features, fake_features)
    return np.mean(sim)
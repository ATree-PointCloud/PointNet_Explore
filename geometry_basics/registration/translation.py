import numpy as np


def estimate_translation(points_P, points_Q):
    t = np.mean(points_Q - points_P, axis=0, keepdims=False)
    return t


def residual_rmse(points_P, points_Q, t):
    residual = points_P + t - points_Q
    return np.sqrt(np.mean(np.sum(residual**2, axis=1)))

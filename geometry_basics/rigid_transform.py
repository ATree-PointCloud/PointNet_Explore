import numpy as np


def make_transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def transform_point(T, p):
    p = np.concatenate([p, [1]])
    new_p = T @ p
    return new_p[:3]


def invert_transform(T):
    R = T[:3, :3]
    t = T[:3, 3]

    invert_T = np.eye(4)
    invert_T[:3, :3] = R.T
    invert_T[:3, 3] = R.T @ t * -1

    return invert_T


def transform_points(T, points):
    n = points.shape[0]
    points = np.concatenate([points, np.ones((n, 1))], axis=1)
    transformed_point = T @ points.T
    return transformed_point[:3, :].T

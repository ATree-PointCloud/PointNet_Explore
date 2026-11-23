import numpy as np


def project_points(points_C, K, width, height):
    points_C = np.asarray(points_C, dtype=np.float64)
    valid = np.isfinite(points_C).all(axis=1) & (points_C[:, 2] > 1e-8)

    indices = np.flatnonzero(valid)
    points = points_C[valid]
    uv = (K @ points.T / points[:, 2]).T[:, :2]
    in_image = (
            np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
    )

    uv = uv[in_image]
    valid[indices] = in_image
    return uv, valid


def backproject_pixels(uv, depth_Z, K):
    uv = np.asarray(uv, dtype=np.float64)
    depth_Z = np.asarray(depth_Z, dtype=np.float64)
    points_C = np.zeros_like(uv)
    points_C[:, 0] = (uv[:, 0] - K[0][2]) / K[0][0]
    points_C[:, 1] = (uv[:, 1] - K[1][2]) / K[1][1]
    points_C = (np.concatenate([points_C, np.ones((points_C.shape[0], 1))], axis=1).T * depth_Z).T

    return points_C

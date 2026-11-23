import numpy as np


def project_kitti(xyz_L, T_cam_velo, R_rect, P2, width, height):
    points_h = np.column_stack([xyz_L, np.ones(len(xyz_L))])
    points_rect = (R_rect @ T_cam_velo @ points_h.T).T
    q = (P2 @ points_rect.T).T

    valid = (
            np.isfinite(points_rect).all(axis=1)
            & np.isfinite(q).all(axis=1)
            & (points_rect[:, 2] > 1e-8)
            & (q[:, 2] > 1e-8)
    )

    # 每一行始终对应原始 xyz_L 中的同一行
    uv = np.full((len(xyz_L), 2), np.nan)
    uv[valid] = q[valid, :2] / q[valid, 2:3]

    valid &= (
        (uv[:, 0] >= 0) & (uv[:, 0] < width)
        & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    )

    return uv, valid

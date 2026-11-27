import numpy as np
from scipy.spatial import cKDTree

from geometry_basics.registration.rigid import estimate_rigid_transform
from geometry_basics.rigid_transform import transform_points, make_transform


def icp_point_to_point(
        point_P,
        point_Q,
        T_init=None,
        max_iterations=100,
        max_correspondence_distance=0.5,
        translation_tol=1e-7,
        rotation_tol=1e-7
):
    T = np.eye(4) if T_init is None else T_init.copy()
    tree = cKDTree(point_Q)
    history = []

    for iteration in range(max_iterations):
        P_current = transform_points(T, point_P)
        distances, indices = tree.query(P_current)
        keep = distances < max_correspondence_distance
        if keep.sum() < 3:
            raise RuntimeError("有效对应点不足，请检查初值和距离门限")

        delta_R, delta_t = estimate_rigid_transform(P_current[keep], point_Q[indices[keep]])
        delta_T = make_transform(delta_R, delta_t)
        T = delta_T @ T

        P_updated = transform_points(T, point_P)
        distances_after, _ = tree.query(P_updated)
        keep_after = distances_after < max_correspondence_distance
        if keep_after.sum() < 3:
            raise RuntimeError("有效对应点不足，请检查初值和距离门限")

        rmse = np.sqrt(np.mean(distances_after[keep_after] ** 2))
        history.append({
            "iteration": iteration + 1,
            "rmse": rmse,
            "correspondences": int(keep_after.sum()),
        })

        rotation_step = np.arccos(np.clip((np.trace(delta_R) - 1) / 2, -1.0, 1.0))

        if np.linalg.norm(delta_t) < translation_tol and rotation_step < rotation_tol:
            break

    return T, history

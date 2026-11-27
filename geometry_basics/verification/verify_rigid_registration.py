import numpy as np
from scipy.spatial.transform import Rotation

from geometry_basics.registration.rigid import (
    estimate_rigid_transform,
    estimate_weighted_transform,
    registration_rmse,
)


def verify_rigid_clean_noisy():
    print("\n=== 已知对应点的刚性配准：无噪声与加噪声 ===")
    rng = np.random.default_rng(42)
    points_P = rng.uniform(-2, 2, size=(100, 3))

    R_true = Rotation.from_rotvec(
        np.deg2rad(25.0) * np.array([0.0, 0.0, 1.0])
    ).as_matrix()
    t_true = np.array([1.0, -0.5, 0.2])

    points_Q_clean = (R_true @ points_P.T).T + t_true
    points_Q_noisy = points_Q_clean + rng.normal(
        0.0, 0.02, size=points_P.shape
    )

    for name, points_Q in [
        ("clean", points_Q_clean),
        ("noisy", points_Q_noisy),
    ]:
        R_est, t_est = estimate_rigid_transform(points_P, points_Q)

        rotation_error_deg = np.rad2deg(
            Rotation.from_matrix(R_est @ R_true.T).magnitude()
        )
        translation_error = np.linalg.norm(t_est - t_true)

        print(name)
        print("det(R)：", np.linalg.det(R_est))
        print("旋转误差 / deg：", rotation_error_deg)
        print("平移误差 / m：", translation_error)
        print("对齐前 RMSE / m：",
              registration_rmse(points_P, points_Q,
                                np.eye(3), np.zeros(3)))
        print("对齐后 RMSE / m：",
              registration_rmse(points_P, points_Q, R_est, t_est))

        assert np.allclose(R_est.T @ R_est, np.eye(3),
                           atol=1e-8, rtol=0)
        assert np.isclose(np.linalg.det(R_est), 1.0,
                          atol=1e-8, rtol=0)

        if name == "clean":
            assert rotation_error_deg < 1e-6
            assert translation_error < 1e-8
            assert registration_rmse(
                points_P, points_Q, R_est, t_est
            ) < 1e-8


def verify_weighted_registration_outliers():
    print("\n=== 加权刚性配准：离群点影响 ===")
    rng = np.random.default_rng(42)
    points_P = rng.uniform(-2, 2, size=(300, 3))
    R_true = Rotation.from_rotvec(
        np.deg2rad(5.0) * np.array([0.0, 0.0, 1.0])
    ).as_matrix()
    t_true = np.array([0.1, -0.05, 0.02])

    rng = np.random.default_rng(123)
    Q_clean = (R_true @ points_P.T).T + t_true
    Q_noisy = Q_clean + rng.normal(0, 0.02, size=Q_clean.shape)

    Q_bad = Q_noisy.copy()
    bad_indices = rng.choice(len(points_P), size=30, replace=False)
    Q_bad[bad_indices] += np.array([2.0, -1.0, 0.5])

    R_robust, t_robust = estimate_rigid_transform(points_P, Q_bad)
    R_initial, t_initial = R_robust.copy(), t_robust.copy()
    delta = 0.10

    for _ in range(20):
        predicted = (R_robust @ points_P.T).T + t_robust
        distances = np.linalg.norm(predicted - Q_bad, axis=1)

        weights = np.minimum(
            1.0, delta / np.maximum(distances, 1e-12)
        )

        R_robust, t_robust = estimate_weighted_transform(
            points_P, Q_bad, weights
        )

    inliers = np.ones(len(points_P), dtype=bool)
    inliers[bad_indices] = False
    rmse_before = registration_rmse(
        points_P[inliers], Q_bad[inliers], R_initial, t_initial
    )
    rmse_after = registration_rmse(
        points_P[inliers], Q_bad[inliers], R_robust, t_robust
    )
    rotation_error_deg = np.rad2deg(
        Rotation.from_matrix(R_robust @ R_true.T).magnitude()
    )

    print("离群点数：", len(bad_indices))
    print("加权前未污染点 RMSE / m：", rmse_before)
    print("加权后未污染点 RMSE / m：", rmse_after)
    print("加权后旋转误差 / deg：", rotation_error_deg)
    print("加权后平移误差 / m：", np.linalg.norm(t_robust - t_true))


def main():
    verify_rigid_clean_noisy()
    verify_weighted_registration_outliers()


if __name__ == "__main__":
    main()

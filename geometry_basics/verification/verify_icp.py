import numpy as np
from scipy.spatial.transform import Rotation

from geometry_basics.registration.icp import icp_point_to_point
from geometry_basics.rigid_transform import make_transform, transform_points


def _icp_case():
    rng = np.random.default_rng(42)
    points_P = rng.uniform(-2, 2, size=(300, 3))
    R_true = Rotation.from_rotvec(
        np.deg2rad(5.0) * np.array([0.0, 0.0, 1.0])
    ).as_matrix()
    t_true = np.array([0.1, -0.05, 0.02])
    points_Q = (R_true @ points_P.T).T + t_true
    return rng, points_P, points_Q, R_true, t_true


def verify_icp_baseline():
    print("\n=== ICP：目标点打乱顺序 ===")
    rng, points_P, points_Q, R_true, t_true = _icp_case()
    points_Q = points_Q[rng.permutation(len(points_Q))]

    T_est, history = icp_point_to_point(points_P, points_Q)
    rotation_error = np.rad2deg(
        Rotation.from_matrix(T_est[:3, :3] @ R_true.T).magnitude()
    )
    translation_error = np.linalg.norm(T_est[:3, 3] - t_true)

    print("迭代次数：", len(history))
    print("最后一轮：", history[-1])
    print("旋转误差 / deg：", rotation_error)
    print("平移误差 / m：", translation_error)

    assert rotation_error < 1e-5
    assert translation_error < 1e-6


def verify_icp_initial_angles():
    print("\n=== ICP：不同初始角度 ===")
    rng, points_P, points_Q, R_true, t_true = _icp_case()
    points_Q = points_Q[rng.permutation(len(points_Q))]

    initial_angles = [0, 20, 60, 120]

    for angle_deg in initial_angles:
        R_init = Rotation.from_rotvec(
            np.deg2rad(angle_deg) * np.array([0.0, 0.0, 1.0])
        ).as_matrix()

        T_init = make_transform(R_init, np.zeros(3))

        T_est, history = icp_point_to_point(
            points_P,
            points_Q,
            T_init=T_init,
            max_iterations=100,
            max_correspondence_distance=0.5,
        )

        rotation_error = np.rad2deg(
            Rotation.from_matrix(T_est[:3, :3] @ R_true.T).magnitude()
        )
        translation_error = np.linalg.norm(T_est[:3, 3] - t_true)

        print(
            f"初始角度={angle_deg:3d}° | "
            f"迭代={len(history)} | "
            f"RMSE={history[-1]['rmse']:.6f} m | "
            f"对应数={history[-1]['correspondences']} | "
            f"旋转误差={rotation_error:.6f}° | "
            f"平移误差={translation_error:.6f} m"
        )


def verify_icp_noise():
    print("\n=== ICP：不同噪声水平 ===")
    _, points_P, points_Q_clean, R_true, t_true = _icp_case()
    rng_noise = np.random.default_rng(123)
    unit_noise = rng_noise.normal(size=points_Q_clean.shape)

    for sigma in [0.0, 0.01, 0.03, 0.10]:
        points_Q_test = points_Q_clean + sigma * unit_noise

        T_est, history = icp_point_to_point(
            points_P,
            points_Q_test,
            max_iterations=100,
            max_correspondence_distance=0.5,
        )

        rotation_error = np.rad2deg(
            Rotation.from_matrix(T_est[:3, :3] @ R_true.T).magnitude()
        )
        translation_error = np.linalg.norm(T_est[:3, 3] - t_true)

        predicted = transform_points(T_est, points_P)
        paired_rmse = np.sqrt(np.mean(np.sum(
            (predicted - points_Q_test) ** 2, axis=1
        )))

        print(
            f"sigma={sigma:.2f} m | "
            f"NN RMSE={history[-1]['rmse']:.6f} m | "
            f"逐行 RMSE={paired_rmse:.6f} m | "
            f"对应数={history[-1]['correspondences']} | "
            f"旋转误差={rotation_error:.6f}° | "
            f"平移误差={translation_error:.6f} m"
        )


def main():
    verify_icp_baseline()
    verify_icp_initial_angles()
    verify_icp_noise()


if __name__ == "__main__":
    main()

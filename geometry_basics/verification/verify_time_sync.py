import numpy as np

from geometry_basics.camera.projection import project_points
from geometry_basics.rigid_transform import make_transform, invert_transform, transform_point


def verify_time_sync():
    print("\n=== 雷达与相机时间差补偿 ===")

    def sensor_pose_W(t, speed=10.0):
        return make_transform(
            np.eye(3),
            np.array([speed*t, 0.0, 0.0])
        )

    K = np.array([
        [400.0, 0.0, 320.0],
        [0.0, 400.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    p_W = np.array([0.0, 0.0, 10.0])
    t_L = 0.0

    T_WL = sensor_pose_W(t_L)
    p_L = transform_point(invert_transform(T_WL), p_W)

    for dt_ms in [0, 10, 50, 100]:
        t_C = dt_ms / 1000.0
        T_WC = sensor_pose_W(t_C)

        p_C_true = transform_point(invert_transform(T_WC), p_W)
        p_C_naive = p_L.copy()

        T_Ct_L0 = invert_transform(T_WC) @ T_WL
        p_C_compensated = transform_point(T_Ct_L0, p_L)

        uv_true, _ = project_points(p_C_true[None, :], K, 640, 480)
        uv_naive, _ = project_points(p_C_naive[None, :], K, 640, 480)
        uv_comp, _ = project_points(p_C_compensated[None, :], K, 640, 480)

        error_before = np.linalg.norm(uv_naive[0] - uv_true[0])
        error_after = np.linalg.norm(uv_comp[0] - uv_true[0])

        print(
            f"{dt_ms:3d} ms | "
            f"真值={uv_true[0]} | "
            f"补偿前={error_before:.6f} px | "
            f"补偿后={error_after:.6f} px"
        )

        assert np.allclose(p_C_compensated, p_C_true,
                           atol=1e-8, rtol=0)


def main():
    verify_time_sync()


if __name__ == "__main__":
    main()

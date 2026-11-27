import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.spatial.transform import Rotation

from geometry_basics.camera.kitti_projection import project_kitti
from geometry_basics.camera.projection import project_points
from geometry_basics.frame_visualization import draw_frame
from geometry_basics.rigid_transform import (
    make_transform, transform_point, transform_points, invert_transform,
)
from geometry_basics.rotation import rot_x, rot_y, rot_z


def verify_rotation():
    print("\n=== 三轴旋转 ===")
    print("绕 z 轴旋转 +90° 后的 x 轴单位向量：", np.matmul(rot_z(np.deg2rad(90)), [1, 0, 0]))
    print("绕 x 轴旋转 +90° 后的 y 轴单位向量：", np.matmul(rot_x(np.deg2rad(90)), [0, 1, 0]))
    print("绕 y 轴旋转 +90° 后的 z 轴单位向量：", np.matmul(rot_y(np.deg2rad(90)), [0, 0, 1]))
    print("绕 z 轴旋转 -90° 后的 x 轴单位向量：", np.matmul(rot_z(np.deg2rad(-90)), [1, 0, 0]))

    for name, fn in [("x", rot_x), ("y", rot_y), ("z", rot_z)]:
        R = fn(np.deg2rad(37))
        print(f"绕 {name} 轴旋转 37°：正交性 = {np.allclose(R.T @ R, np.eye(3))}，"
              f"行列式为 1 = {np.isclose(np.linalg.det(R), 1.0)}")

    p = np.array([0.0, 1.0, 0.0])
    theta = np.deg2rad(90)

    # 先绕固定 x 轴，再绕固定 z 轴
    p_xz = rot_z(theta) @ rot_x(theta) @ p

    # 先绕固定 z 轴，再绕固定 x 轴
    p_zx = rot_x(theta) @ rot_z(theta) @ p

    print("先 x 后 z：", p_xz)
    print("先 z 后 x：", p_zx)


def verify_rigid_transform():
    print("\n=== 刚性变换：单点与点集 ===")
    R = rot_z(np.deg2rad(90))
    t = np.array([1.0, 2.0, 0.0])
    p_B = np.array([1.0, 0.0, 0.0])
    T_AB = make_transform(R, t)
    p_A_direct = R @ p_B + t
    p_A_homogeneous = transform_point(T_AB, p_B)
    print("单点直接计算与齐次坐标一致：", np.allclose(p_A_direct, p_A_homogeneous))
    T_BA = invert_transform(T_AB)
    print("单点往返一致：", np.allclose(transform_point(T_BA, p_A_homogeneous), p_B))

    points = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ], dtype=np.float64)

    R = rot_z(np.deg2rad(90))
    t = np.array([1.0, 2.0, 0.0])

    T_AB = make_transform(R, t)

    p_A_direct = (R @ points.T).T + t
    p_A_homogeneous = transform_points(T_AB, points)

    print("点集直接计算结果：\n", p_A_direct)
    print("点集齐次坐标计算结果：\n", p_A_homogeneous)
    print("点集直接计算与齐次坐标一致：", np.allclose(p_A_direct, p_A_homogeneous))

    T_BA = invert_transform(T_AB)

    print("正逆变换相乘为单位矩阵：", np.allclose(T_BA @ T_AB, np.eye(4)))
    print("点集往返变换一致：", np.allclose(transform_points(T_BA, p_A_homogeneous), points))

    # 通用求逆仅用于核对你的实现
    print("专用求逆与 NumPy 通用求逆一致：", np.allclose(T_BA, np.linalg.inv(T_AB)))

    # 1. 批量计算与逐点计算一致
    pointwise = np.array([transform_point(T_AB, p) for p in points])
    print("逐点与批量一致：", np.allclose(pointwise, p_A_homogeneous))

    # 2. 往返最大绝对误差
    recovered = transform_points(T_BA, p_A_homogeneous)
    max_error = np.max(np.abs(recovered - points))
    print("往返最大误差：", max_error)
    assert max_error < 1e-8

    # 3. 两点间距离不变：选择立方体对角线
    distance_before = np.linalg.norm(points[7] - points[0])
    distance_after = np.linalg.norm(
        p_A_homogeneous[7] - p_A_homogeneous[0]
    )
    print("距离保持：", np.isclose(distance_before, distance_after))


def verify_frame_chain():
    print("\n=== 坐标系链：世界系、车体系、雷达系 ===")
    theta = np.deg2rad(90)

    T_BL = make_transform(
        rot_z(theta),
        np.array([1.0, 0.0, 1.0])
    )

    T_WB = make_transform(
        rot_z(theta),
        np.array([10.0, 0.0, 0.0])
    )

    p_L = np.array([1.0, 0.0, 0.0])

    # 路径一：逐级转换
    p_B = transform_point(T_BL, p_L)
    p_W_stepwise = transform_point(T_WB, p_B)

    # 路径二：先组合矩阵，再转换
    T_WL = T_WB @ T_BL
    p_W_combined = transform_point(T_WL, p_L)

    print("车体系坐标：", p_B)
    print("世界系坐标（逐级）：", p_W_stepwise)
    print("世界系坐标（组合）：", p_W_combined)
    print("两条路径一致：", np.allclose(p_W_stepwise, p_W_combined))

    # 雷达原点在世界系中的位置
    origin_L = np.zeros(3)
    print("雷达原点的世界坐标：", transform_point(T_WL, origin_L))

    T_LW = invert_transform(T_WL)
    p_L_recovered = transform_point(T_LW, p_W_combined)

    print("还原到雷达系：", p_L_recovered)
    print("往返一致：", np.allclose(p_L_recovered, p_L))

    R_expected = T_WB[:3, :3] @ T_BL[:3, :3]
    t_expected = T_WB[:3, :3] @ T_BL[:3, 3] + T_WB[:3, 3]
    print("组合旋转一致：", np.allclose(R_expected, T_WL[:3, :3]))
    print("组合平移一致：", np.allclose(t_expected, T_WL[:3, 3]))


def verify_quaternion():
    print("\n=== 四元数与旋转矩阵 ===")
    R = rot_z(np.deg2rad(90))

    rotation = Rotation.from_matrix(R)
    q = rotation.as_quat()
    R_recovered = Rotation.from_quat(q).as_matrix()

    print("旋转矩阵：", R)
    print("四元数：", q)
    print("四元数长度：", np.linalg.norm(q))
    print("矩阵往返一致：", np.allclose(R, R_recovered))

    p = np.array([1, 0, 0])
    p_matrix = R @ p
    p_quaternion = Rotation.from_quat(q).apply(p)


    print("矩阵结果：", p_matrix)
    print("四元数结果：", p_quaternion)
    print("结果一致：", np.allclose(p_matrix, p_quaternion))

    p_recovered = rotation.inv().apply(p_quaternion)
    print("逆旋转还原：", np.allclose(p_recovered, p))

    R_positive = Rotation.from_quat(q).as_matrix()
    R_negative = Rotation.from_quat(-q).as_matrix()

    print("q 与 -q 的旋转一致：",
          np.allclose(R_positive, R_negative))


def verify_random_transform():
    print("\n=== 100 组随机刚性变换 ===")
    rng = np.random.default_rng(42)
    max_roundtrip_error = 0.0

    for i in range(100):
        # 随机旋转向量：方向表示轴，长度表示角度（弧度）
        rotvec = rng.normal(size=3)
        R = Rotation.from_rotvec(rotvec).as_matrix()

        t = rng.uniform(-10, 10, size=3)
        points = rng.uniform(-5, 5, size=(20, 3))

        T = make_transform(R, t)
        T_inv = invert_transform(T)

        assert np.allclose(T_inv, np.linalg.inv(T)), f"第 {i + 1} 组：逆变换检查失败"

        transformed = transform_points(T, points)
        recovered = transform_points(T_inv, transformed)
        error = np.max(np.abs(recovered - points))
        max_roundtrip_error = max(error, max_roundtrip_error)
        assert error < 1e-8, f"第 {i + 1} 组：往返误差过大，error={error}"

        pointwise = np.array([transform_point(T, p) for p in points])

        assert np.allclose(transformed, pointwise, atol=1e-8, rtol=0), f"第 {i + 1} 组：批量与逐点转换不一致"

        distance_before = np.linalg.norm(points[0] - points[1])
        distance_after = np.linalg.norm(transformed[0] - transformed[1])

        assert np.isclose(distance_before, distance_after, atol=1e-8, rtol=0), f"第 {i + 1} 组：两点间距离发生变化"

    print("100 组检查全部通过")
    print(f"整个实验的最大往返误差：{max_roundtrip_error:.3e}")


def verify_moving_lidar(show_plots=False):
    print("\n=== 运动中的车体与固定安装的雷达 ===")
    T_BL = make_transform(rot_z(np.deg2rad(90)), np.array([1.0, 0.0, 1.0]))
    angles = np.linspace(0, np.pi / 2, 50)
    radius = 5.0

    body_positions = []
    lidar_positions = []
    body_poses = []
    lidar_poses = []

    for angle in angles:
        # 圆弧起点为世界原点；车体 x 轴沿运动切线方向
        position_W = np.array([
            radius * np.sin(angle),
            radius * (1 - np.cos(angle)),
            0.0
        ])

        T_WB = make_transform(rot_z(angle), position_W)

        T_WL = T_WB @ T_BL

        # 刚性安装：两个原点的距离始终为 sqrt(2)
        mounting_distance = np.linalg.norm(T_WL[:3, 3] - T_WB[:3, 3])
        assert np.isclose(mounting_distance, np.sqrt(2), atol=1e-8, rtol=0)

        # 无论车体如何移动，恢复出的安装外参都相同
        T_BL_recovered = invert_transform(T_WB) @ T_WL
        assert np.allclose(T_BL_recovered, T_BL, atol=1e-8, rtol=0)

        body_positions.append(T_WB[:3, 3].copy())
        lidar_positions.append(T_WL[:3, 3].copy())

        body_poses.append(T_WB)
        lidar_poses.append(T_WL)

    body_positions = np.array(body_positions)
    lidar_positions = np.array(lidar_positions)

    p_W = np.array([8.0, 3.0, 1.0])

    point_coords_L = []
    max_world_error = 0.0

    for T_WL in lidar_poses:
        # 世界系 → 当前帧雷达系
        p_L = transform_point(invert_transform(T_WL), p_W)
        point_coords_L.append(p_L)

        # 当前帧雷达系 → 世界系
        p_W_recovered = transform_point(T_WL, p_L)
        error = np.max(np.abs(p_W_recovered - p_W))
        max_world_error = max(max_world_error, error)

    point_coords_L = np.array(point_coords_L)

    print("首帧雷达坐标：", point_coords_L[0])
    print("末帧雷达坐标：", point_coords_L[-1])
    print("世界坐标最大还原误差：", max_world_error)
    assert max_world_error < 1e-8

    if show_plots:
        fig, ax = plt.subplots(figsize=(9, 4))

        for i, label in enumerate(["x_L", "y_L", "z_L"]):
            ax.plot(point_coords_L[:, i], label=label)

        ax.set_xlabel("Frame index")
        ax.set_ylabel("Point coordinate / m")
        ax.set_title("Fixed world point expressed in moving LiDAR frame")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()
        plt.show()

        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")

        # 两条原点轨迹
        ax.plot(
            body_positions[:, 0],
            body_positions[:, 1],
            body_positions[:, 2],
            color="tab:orange",
            linewidth=2,
            label="Body origin trajectory"
        )

        ax.plot(
            lidar_positions[:, 0],
            lidar_positions[:, 1],
            lidar_positions[:, 2],
            color="tab:purple",
            linewidth=2,
            label="LiDAR origin trajectory"
        )

        # 第 0、25、49 帧：起点、中间采样帧、终点
        selected_indices = [0, len(angles) // 2, len(angles) - 1]

        for k in selected_indices:
            draw_frame(ax, body_poses[k], f"B{k}", length=0.7)
            draw_frame(ax, lidar_poses[k], f"L{k}", length=0.7)

            # 连接同一时刻的车体原点与雷达原点
            origins = np.array([
                body_positions[k],
                lidar_positions[k]
            ])

            ax.plot(
                origins[:, 0],
                origins[:, 1],
                origins[:, 2],
                color="gray",
                linestyle="--",
                alpha=0.7
            )

        # 三个方向采用相同范围和比例，避免距离视觉失真
        ax.set_xlim(-1, 7)
        ax.set_ylim(-1, 7)
        ax.set_zlim(-3, 5)
        ax.set_box_aspect((1, 1, 1))

        ax.set_xlabel("World X / m")
        ax.set_ylabel("World Y / m")
        ax.set_zlabel("World Z / m")
        ax.set_title("Moving body with a fixed LiDAR mounting")
        ax.view_init(elev=30, azim=-60)

        ax.legend()
        plt.tight_layout()
        plt.show()


def verify_frame_visualization():
    print("\n=== 世界系、车体系和雷达系可视化 ===")
    theta = np.deg2rad(90)

    T_BL = make_transform(
        rot_z(theta),
        np.array([1.0, 0.0, 1.0])
    )

    T_WB = make_transform(
        rot_z(theta),
        np.array([10.0, 0.0, 0.0])
    )

    p_L = np.array([1.0, 0.0, 0.0])

    T_WW = np.eye(4)
    T_WL = T_WB @ T_BL

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    draw_frame(ax, T_WW, "W")
    draw_frame(ax, T_WB, "B")
    draw_frame(ax, T_WL, "L")

    p_W = transform_point(T_WL, p_L)
    print("雷达系观测点在世界系中的坐标：", p_W)

    ax.scatter(*p_W, color="purple", s=60, label="observed point")
    ax.text(*p_W, " P")

    ax.set_xlabel("World X / m")
    ax.set_ylabel("World Y / m")
    ax.set_zlabel("World Z / m")

    # 各方向每米的显示长度相同
    ax.set_xlim(-1, 12)
    ax.set_ylim(-3, 4)
    ax.set_zlim(-2, 4)
    ax.set_box_aspect((13, 7, 6))

    ax.legend()
    plt.tight_layout()
    plt.show()



def verify_lidar_camera_projection(show_plots=False):
    print("\n=== 雷达到相机的外参与投影 ===")
    K = np.array([
        [400.0, 0.0, 320.0],
        [0.0, 400.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    R_CL = np.array([
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ])

    T_CL = make_transform(R_CL, np.zeros(3))

    points_L = np.array([
        [5.0,  0.0, 0.0],  # 前方
        [5.0,  1.0, 0.0],  # 前方偏左
        [5.0, -1.0, 0.0],  # 前方偏右
        [5.0,  0.0, 1.0],  # 前方偏上
    ])

    points_C = transform_points(T_CL, points_L)
    uv, valid = project_points(points_C, K, width=640, height=480)

    print("相机与雷达原点重合时，相机坐标：\n", points_C)
    print("相机与雷达原点重合时，像素坐标：\n", uv)
    print("相机与雷达原点重合时，有效掩码：", valid)

    camera_origin_L = np.array([0.2, 0.0, 0.1])
    t_CL = -R_CL @ camera_origin_L
    T_CL = make_transform(R_CL, t_CL)

    points_C = transform_points(T_CL, points_L)
    points_camera_origin_L = transform_point(T_CL, camera_origin_L)
    uv, valid = project_points(points_C, K, width=640, height=480)

    print("相机原点在雷达系中的坐标为 [0.2, 0, 0.1] 时，外参平移 t_CL：", t_CL)
    print("相机原点转换到相机系：", points_camera_origin_L)
    print("相机与雷达原点不重合时，相机坐标：\n", points_C)
    print("相机与雷达原点不重合时，像素坐标：\n", uv)

    ys = np.linspace(-2, 2, 21)
    zs = np.linspace(-1, 1, 11)

    yy, zz = np.meshgrid(ys, zs)

    wall_L = np.column_stack([
        np.full(yy.size, 5.0),
        yy.ravel(),
        zz.ravel(),
    ])

    wall_C = transform_points(T_CL, wall_L)

    # 相机三维坐标 → 像素坐标
    wall_uv, wall_valid = project_points(
        wall_C, K, width=640, height=480
    )

    print("墙面深度均为 4.8：",
          np.allclose(wall_C[:, 2], 4.8))
    print("有效点数：", wall_valid.sum(), "/", len(wall_L))
    print("墙面投影的 u 范围：", wall_uv[:, 0].min(), wall_uv[:, 0].max())
    print("墙面投影的 v 范围：", wall_uv[:, 1].min(), wall_uv[:, 1].max())

    if show_plots:
        fig, ax = plt.subplots()
        ax.imshow(
            np.zeros((480, 640)),
            cmap="gray", vmin=0, vmax=1
        )
        ax.scatter(wall_uv[:, 0], wall_uv[:, 1], color="red", s=10)
        ax.set_xlabel("u / pixel")
        ax.set_ylabel("v / pixel")
        ax.set_title("Wall projected onto image")
        plt.tight_layout()
        plt.show()


def verify_kitti_projection(show_plots=False):
    print("\n=== KITTI 标定与外参扰动 ===")
    project_root = Path(__file__).resolve().parent.parent.parent
    sample_dir = project_root / "data" / "kitti_sample"

    sample_id = "000000"
    image_path = sample_dir / f"{sample_id}.png"
    points_path = sample_dir / f"{sample_id}.bin"
    calib_path = sample_dir / f"{sample_id}.txt"

    image = plt.imread(image_path)
    raw = np.fromfile(points_path, dtype=np.float32)

    assert raw.size % 4 == 0, "文件长度不符合每点四个 float32 的格式"
    points = raw.reshape(-1, 4)

    calib = {}
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, value = line.split(":", 1)
        calib[key] = np.fromstring(value, dtype=np.float32, sep=" ")

    P2 = calib["P2"].reshape(3, 4)
    T_cam_velo = np.eye(4)
    T_cam_velo[:3, :] = calib["Tr_velo_to_cam"].reshape(3, 4)
    R_rect = np.eye(4)
    R_rect[:3, :3] = calib["R0_rect"].reshape(3, 3)

    # 第四列反射强度不能充当齐次坐标，必须另补 1
    xyz_L = points[:, :3].astype(np.float64)
    finite = np.isfinite(xyz_L).all(axis=1)
    xyz_L = xyz_L[finite]

    # ---------- 构造三组外参 ----------
    T_original = T_cam_velo.copy()

    # 平移扰动：未校正参考相机系 x 分量增加 0.1 米
    T_translation = T_original.copy()
    T_translation[0, 3] += 0.1

    # 旋转扰动：只修改旋转部分，平移不变
    delta_R = Rotation.from_rotvec(
        np.deg2rad(1.0) * np.array([0.0, 1.0, 0.0])
    ).as_matrix()

    T_rotation = T_original.copy()
    T_rotation[:3, :3] = delta_R @ T_original[:3, :3]

    experiments = [
        ("Original", T_original),
        ("Translation: camera x +0.1 m", T_translation),
        ("Rotation: camera y +1 deg", T_rotation),
    ]

    height, width = image.shape[:2]

    # ---------- 固定每个点的颜色 ----------
    # 三张图都用原始外参下的深度着色，
    # 保证同一个雷达点在不同实验中颜色相同。
    points_L_h = np.column_stack([
        xyz_L,
        np.ones(len(xyz_L))
    ])

    points_rect_original = (
            R_rect @ T_original @ points_L_h.T
    ).T

    depth_original = points_rect_original[:, 2]
    norm = Normalize(vmin=0, vmax=50)

    # ---------- 绘制三张叠图 ----------
    if show_plots:
        fig, axes = plt.subplots(
            3, 1,
            figsize=(16, 12),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )

        for ax, (title, T_test) in zip(axes, experiments):
            uv, valid = project_kitti(xyz_L, T_test, R_rect, P2, width, height)

            ax.imshow(image)

            scatter = ax.scatter(
                uv[valid, 0],
                uv[valid, 1],
                c=depth_original[valid],
                cmap="turbo",
                norm=norm,
                s=1,
                linewidths=0,
            )

            ax.set_xlim(-0.5, width - 0.5)
            ax.set_ylim(height - 0.5, -0.5)
            ax.set_aspect("equal")
            ax.set_ylabel("v / pixel")
            ax.set_title(f"{title} | valid points: {valid.sum()}")

        axes[-1].set_xlabel("u / pixel")

        fig.colorbar(
            scatter,
            ax=axes.tolist(),
            label="Depth under original calibration / m",
            shrink=0.85,
            pad=0.02,
        )

        plt.show()


    uv_base, valid_base = project_kitti(
        xyz_L, T_original, R_rect, P2, width, height
    )

    for name, T_test in [
        ("translation +0.1 m", T_translation),
        ("rotation +1 deg", T_rotation),
    ]:
        uv_test, valid_test = project_kitti(
            xyz_L, T_test, R_rect, P2, width, height
        )

        common = valid_base & valid_test
        shift = np.linalg.norm(uv_test[common] - uv_base[common], axis=1)

        print(name)
        print("共同有效点数：", common.sum())
        print("像素位移中位数：", np.median(shift))
        print("像素位移 P90：", np.percentile(shift, 90))


def main():
    show_plots = "--plot" in sys.argv[1:]
    verify_rotation()
    verify_rigid_transform()
    verify_frame_chain()
    verify_quaternion()
    verify_random_transform()
    verify_moving_lidar(show_plots=show_plots)
    verify_lidar_camera_projection(show_plots=show_plots)
    verify_kitti_projection(show_plots=show_plots)
    if show_plots:
        verify_frame_visualization()


if __name__ == "__main__":
    main()

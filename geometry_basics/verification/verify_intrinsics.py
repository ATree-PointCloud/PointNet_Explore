import sys

import matplotlib.pyplot as plt
import numpy as np

from geometry_basics.camera.distortion import apply_radial_distortion
from geometry_basics.camera.projection import backproject_pixels, project_points


def verify_camera_projection(show_plots=False):
    print("\n=== 相机投影与反投影 ===")
    K = np.array([
        [400.0, 0.0, 320.0],
        [0.0, 400.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    points_C = np.array([
        [0, 0, 2],  # A
        [1, 0, 2],  # B
        [1, 0, 4],  # C
        [0, 1, 2],  # D
        [0, 0, -2],  # E：相机后方
        [4, 0, 2],  # F：图像外
    ], dtype=np.float64)

    uv, valid = project_points(points_C, K, width=640, height=480)
    depth_Z = points_C[valid, 2]
    recovered = backproject_pixels(uv, depth_Z, K)
    print("投影与反投影往返一致：", np.allclose(recovered, points_C[valid], atol=1e-8, rtol=0))

    if show_plots:
        fig, ax = plt.subplots()
        ax.imshow(np.zeros((480, 640)), cmap="gray", vmin=0, vmax=1)
        ax.scatter(uv[:, 0], uv[:, 1], color="red")
        ax.set_title("Synthetic point projection")
        plt.show()


    uv_single = np.array([520.0, 240.0])
    distance_r = np.sqrt(5.0)

    pixel_h = np.array([uv_single[0], uv_single[1], 1.0])
    direction = np.linalg.solve(K, pixel_h)

    point_from_range = distance_r * direction / np.linalg.norm(direction)

    print("视线方向：", direction)
    print("径向距离恢复的点：", point_from_range)
    print("恢复正确：",
          np.allclose(point_from_range, [1, 0, 2]))

    print("有效掩码：", valid)


def verify_radial_distortion(show_plots=False):
    print("\n=== 简化径向畸变 ===")

    fx = fy = 400.0
    cx, cy = 320.0, 240.0

    # 直接生成归一化平面上的点阵
    xs = np.linspace(-0.6, 0.6, 13)
    ys = np.linspace(-0.4, 0.4, 9)
    xx, yy = np.meshgrid(xs, ys)

    x = xx.ravel()
    y = yy.ravel()

    # 理想像素坐标
    u = fx * x + cx
    v = fy * y + cy

    # 简化径向畸变
    k1 = 0.3
    xd, yd = apply_radial_distortion(x, y, k1)

    ud = fx * xd + cx
    vd = fy * yd + cy

    if show_plots:
        fig, ax = plt.subplots(figsize=(8, 6))

        ax.scatter(u, v, s=15, label="Ideal")
        ax.scatter(ud, vd, s=15, label="Distorted")

        # 连线表示每个点的像素位移
        for i in range(len(u)):
            ax.plot(
                [u[i], ud[i]], [v[i], vd[i]],
                color="gray", linewidth=0.5
            )

        ax.set_xlim(0, 640)
        ax.set_ylim(480, 0)
        ax.set_aspect("equal")
        ax.set_xlabel("u / pixel")
        ax.set_ylabel("v / pixel")
        ax.legend()
        ax.set_title("Ideal vs radial distortion")
        plt.tight_layout()
        plt.show()


    pixel_displacement = np.hypot(ud - u, vd - v)
    print("最大像素位移：", pixel_displacement.max())


def main():
    show_plots = "--plot" in sys.argv[1:]
    verify_camera_projection(show_plots=show_plots)
    verify_radial_distortion(show_plots=show_plots)


if __name__ == "__main__":
    main()

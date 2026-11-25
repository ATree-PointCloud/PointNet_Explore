import numpy as np


def estimate_translation(points_P, points_Q):
    t = np.mean(points_Q - points_P, axis=0, keepdims=False)
    return t


def residual_rmse(points_P, points_Q, t):
    residual = points_P + t - points_Q
    return np.sqrt(np.mean(np.sum(residual**2, axis=1)))


if __name__ == '__main__':
    rng = np.random.default_rng(42)

    points_P = rng.uniform(-2, 2, size=(100, 3))
    t_true = np.array([1.0, -0.5, 0.2])

    # 实验一：无噪声
    points_Q_clean = points_P + t_true

    # 实验二：目标点每个坐标分量加入标准差为 0.02 米的噪声
    noise = rng.normal(0.0, 0.02, size=points_P.shape)
    points_Q_noisy = points_Q_clean + noise

    for name, points_Q in [
        ("clean", points_Q_clean),
        ("noisy", points_Q_noisy),
    ]:
        t_est = estimate_translation(points_P, points_Q)

        print(name)
        print("估计平移：", t_est)
        print("平移估计误差 / m：", np.linalg.norm(t_est - t_true))
        print("对齐前 RMSE / m：",
              residual_rmse(points_P, points_Q, np.zeros(3)))
        print("对齐后 RMSE / m：",
              residual_rmse(points_P, points_Q, t_est))

    points_Q_outlier = points_Q_noisy.copy()
    points_Q_outlier[0] += np.array([5.0, 0.0, 0.0])

    t_outlier = estimate_translation(points_P, points_Q_outlier)

    print("含离群点的估计：", t_outlier)
    print("相对原估计的变化：",
          t_outlier - estimate_translation(points_P, points_Q_noisy))
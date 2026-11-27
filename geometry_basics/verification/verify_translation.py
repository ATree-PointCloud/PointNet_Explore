import numpy as np

from geometry_basics.registration.translation import estimate_translation, residual_rmse


def _translation_case():
    rng = np.random.default_rng(42)
    points_P = rng.uniform(-2, 2, size=(100, 3))
    t_true = np.array([1.0, -0.5, 0.2])
    points_Q_clean = points_P + t_true
    noise = rng.normal(0.0, 0.02, size=points_P.shape)
    points_Q_noisy = points_Q_clean + noise
    return points_P, t_true, points_Q_clean, points_Q_noisy


def verify_translation_clean_noisy():
    print("\n=== 最小二乘平移估计：无噪声与加噪声 ===")
    points_P, t_true, points_Q_clean, points_Q_noisy = _translation_case()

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


def verify_translation_outlier():
    print("\n=== 最小二乘平移估计：离群点影响 ===")
    points_P, _, _, points_Q_noisy = _translation_case()
    points_Q_outlier = points_Q_noisy.copy()
    points_Q_outlier[0] += np.array([5.0, 0.0, 0.0])

    t_outlier = estimate_translation(points_P, points_Q_outlier)

    print("含离群点的估计：", t_outlier)
    print("相对原估计的变化：",
          t_outlier - estimate_translation(points_P, points_Q_noisy))


def main():
    verify_translation_clean_noisy()
    verify_translation_outlier()


if __name__ == "__main__":
    main()

import numpy as np


def estimate_rigid_transform(points_P, points_Q):
    centoird_P = points_P.mean(axis=0)
    centoird_Q = points_Q.mean(axis=0)

    P_centered = points_P - centoird_P
    Q_centered = points_Q - centoird_Q

    H = P_centered.T @ Q_centered
    U, singular_values, Vt = np.linalg.svd(H)

    V = Vt.T
    D = np.diag([1, 1, np.linalg.det(V @ U.T)])
    R = V @ D @ U.T
    t = centoird_Q - R @ centoird_P

    return R, t


def estimate_weighted_transform(P, Q, weights):
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()

    center_P = np.sum(P * w[:, None], axis=0)
    center_Q = np.sum(Q * w[:, None], axis=0)

    Pc = P - center_P
    Qc = Q - center_Q

    H = (Pc * w[:, None]).T @ Qc
    U, _, Vt = np.linalg.svd(H)

    V = Vt.T
    D = np.eye(3)
    D[2, 2] = np.linalg.det(V @ U.T)

    R = V @ D @ U.T
    t = center_Q - R @ center_P
    return R, t


def registration_rmse(points_P, points_Q, R, t):
    predicted = (R @ points_P.T).T + t
    residual = predicted - points_Q
    return np.sqrt(np.mean(np.sum(np.square(residual), axis=1)))

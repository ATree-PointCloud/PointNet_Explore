import numpy as np


def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    rot_matrix = np.array([[1, 0, 0],
                           [0, c, -s],
                           [0, s, c]])
    return rot_matrix


def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    rot_matrix = np.array([[c, 0, s],
                           [0, 1, 0],
                           [-s, 0, c]])
    return rot_matrix


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    rot_matrix = np.array([[c, -s, 0],
                           [s, c, 0],
                           [0, 0, 1]])
    return rot_matrix

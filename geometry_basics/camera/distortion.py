def apply_radial_distortion(x, y, k1):
    r2 = x**2 + y**2
    scale = 1 + k1 * r2
    xd = x * scale
    yd = y * scale
    return xd, yd

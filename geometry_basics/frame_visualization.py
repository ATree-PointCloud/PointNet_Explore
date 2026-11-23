def draw_frame(ax, T_WA, name, length=1.0):
    origin = T_WA[:3, 3]
    R = T_WA[:3, :3]

    for i, (color, axis_name) in enumerate(
        zip(["r", "g", "b"], ["x", "y", "z"])
    ):
        direction = R[:, i] * length
        ax.quiver(
            *origin,
            *direction,
            color=color,
            arrow_length_ratio=0.15,
        )

        endpoint = origin + direction
        ax.text(*endpoint, f"{name}_{axis_name}", color=color)

    ax.scatter(*origin, color="k", s=20)
    ax.text(*origin, f" {name}")

"""三维图共用的部分。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from least_squares import fit_linear, plot_fonts

MANY_POINTS = 150


def _draw_points(ax, data, fitted):
    """画数据点和误差线。fitted 是每个点在拟合结果上对应的位置。"""
    x, y, z = data.T
    many = len(data) > MANY_POINTS  # 点太多时画小一点，也不画误差线，否则看不清
    if not many:
        for i, (point, target) in enumerate(zip(data, fitted)):
            ax.plot(*np.array([target, point]).T, color="#666666", linewidth=1,
                    label="Residual" if i == 0 else None, zorder=2)
    ax.scatter(x, y, z, s=10 if many else 40, color="#257de0", edgecolor="white",
               linewidth=0.3 if many else 1, depthshade=False, label="Data", zorder=3)


def _finish(fig, ax, title, columns, path):
    ax.set_title(title)
    ax.set_xlabel(columns[0], labelpad=8)
    ax.set_ylabel(columns[1], labelpad=8)
    ax.set_zlabel(columns[2])
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def _new_axes():
    fig = plt.figure(figsize=(8, 6.5))
    return fig, fig.add_subplot(projection="3d", computed_zorder=False)


def save_surface_plot(data, predict, title, columns, path, label):
    """画出数据点和平面或曲面。predict 由每行一个 (x, y) 的数组算出 z。"""
    x, y, z = data.T
    grid_x, grid_y = np.meshgrid(np.linspace(x.min(), x.max(), 40),
                                 np.linspace(y.min(), y.max(), 40))
    grid_z = predict(np.column_stack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
    fitted = np.column_stack([x, y, predict(data[:, :2])])

    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = _new_axes()
        ax.plot_surface(grid_x, grid_y, grid_z, color="#f47230", alpha=0.35, shade=False,
                        linewidth=0, antialiased=False, label=label, zorder=1)
        # 稀疏的网格线让曲面的起伏更清楚
        ax.plot_wireframe(grid_x, grid_y, grid_z, rcount=9, ccount=9,
                          color="#f47230", linewidth=0.7, alpha=0.8, zorder=1.5)
        _draw_points(ax, data, fitted)
        # 从朝下倾斜的一侧看过去，避免平面看起来像一条线
        view_x, view_y = np.where(fit_linear(data[:, :2], z).slopes > 0, -1, 1)
        ax.view_init(elev=22, azim=np.degrees(np.arctan2(view_y, view_x)))
        _finish(fig, ax, title, columns, path)


def save_line_plot(data, predict, title, columns, path):
    """画出数据点和空间直线。predict 由 x 算出直线上的 (x, y, z)。"""
    x = data[:, 0]
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = _new_axes()
        ax.plot(*predict(np.array([x.min(), x.max()])).T, color="#f47230", linewidth=2.5,
                label="Least-squares line", zorder=2.5)
        _draw_points(ax, data, predict(x))
        ax.view_init(elev=22, azim=-60)
        _finish(fig, ax, title, columns, path)

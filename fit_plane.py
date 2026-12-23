"""从 Excel 读取三维数据，用最小二乘法拟合平面 z = a*x + b*y + c。

用法：
    python fit_plane.py examples/plane_3d.xlsx
    python fit_plane.py 数据.xlsx --x 温度 --y 压力 --z 体积
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from least_squares import (add_common_arguments, format_equation, load_and_fit,
                           plot_fonts, print_report)


def save_plot(data, fit, equation, columns, path):
    """画出数据点、拟合平面和每个点到平面的竖直误差，保存成 PNG。"""
    x, y, z = data.T
    grid_x, grid_y = np.meshgrid([x.min(), x.max()], [y.min(), y.max()])
    grid_z = fit.predict(np.column_stack([grid_x.ravel(), grid_y.ravel()])).reshape(2, 2)
    fitted = fit.predict(data[:, :2])

    with plt.rc_context({"font.family": plot_fonts()}):
        fig = plt.figure(figsize=(8, 6.5))
        ax = fig.add_subplot(projection="3d", computed_zorder=False)
        ax.plot_surface(grid_x, grid_y, grid_z, color="#f47230", alpha=0.3,
                        shade=False, label="Least-squares plane", zorder=1)
        for i in range(len(x)):
            ax.plot([x[i], x[i]], [y[i], y[i]], [fitted[i], z[i]], color="#666666",
                    linewidth=1, label="Residual" if i == 0 else None, zorder=2)
        ax.scatter(x, y, z, s=40, color="#257de0", edgecolor="white",
                   linewidth=1, depthshade=False, label="Data", zorder=3)
        ax.set_title(f"{equation}    R² = {fit.r_squared:.4f}")
        ax.set_xlabel(columns[0])
        ax.set_ylabel(columns[1])
        ax.set_zlabel(columns[2])
        # 从平面朝下倾斜的一侧看过去，避免平面看起来像一条线
        view_x, view_y = np.where(fit.slopes > 0, -1, 1)
        ax.view_init(elev=22, azim=np.degrees(np.arctan2(view_y, view_x)))
        ax.legend(frameon=False, loc="upper left")
        fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.3)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合平面")
    add_common_arguments(parser)
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    parser.add_argument("--z", help="z 的列名，默认第三列")
    args = parser.parse_args(argv)

    data, columns, skipped, fit, output = load_and_fit(args, [args.x, args.y, args.z])
    equation = format_equation(fit, "z", ["x", "y"])
    save_plot(data, fit, equation, columns, output)
    print_report(fit, equation, skipped, output)


if __name__ == "__main__":
    main()

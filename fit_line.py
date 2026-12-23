"""从 Excel 读取二维数据，用最小二乘法拟合直线 y = a*x + b。

用法：
    python fit_line.py examples/line_2d.xlsx
    python fit_line.py 数据.xlsx --x 温度 --y 长度 --sheet Sheet1
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from least_squares import (add_common_arguments, format_equation, load_and_fit,
                           plot_fonts, print_report)


def save_plot(data, fit, equation, columns, path, label="Least-squares line"):
    """画出数据点、拟合出的线和 95% 置信带，保存成 PNG。"""
    x, y = data.T
    line_x = np.linspace(x.min(), x.max(), 200)
    line_y = fit.predict(line_x[:, None])

    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        if fit.dof > 0:
            half = fit.t_value * fit.mean_error(line_x[:, None])
            ax.fill_between(line_x, line_y - half, line_y + half, color="#f47230",
                            alpha=0.2, linewidth=0, label="95% confidence band")
        ax.plot(line_x, line_y, color="#f47230", linewidth=2, label=label)
        ax.scatter(x, y, s=64, color="#257de0", edgecolor="white",
                   linewidth=1.5, zorder=3, label="Data")
        ax.set_title(f"{equation}    R² = {fit.r_squared:.4f}", loc="left")
        ax.set_xlabel(columns[0])
        ax.set_ylabel(columns[1])
        ax.grid(color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合直线")
    add_common_arguments(parser)
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    args = parser.parse_args(argv)

    data, columns, skipped, fit, output = load_and_fit(args, [args.x, args.y])
    equation = format_equation(fit, "y", ["x"])
    save_plot(data, fit, equation, columns, output)
    print_report(fit, equation, skipped, output)


if __name__ == "__main__":
    main()

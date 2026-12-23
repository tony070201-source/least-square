"""从 Excel 读取三维数据，用最小二乘法拟合空间直线。

直线写成 y = a*x + b、z = c*x + d：x 每变一点，y 和 z 各按固定的比例变。
误差算在 y 和 z 上，所以两个方程可以分开拟合。

用法：
    python fit_line_3d.py examples/line_3d.xlsx
    python fit_line_3d.py 数据.xlsx --x 时间 --y 东西位置 --z 南北位置
"""

import argparse

import numpy as np

from least_squares import (add_common_arguments, fit_linear, format_equation, load_and_fit,
                           print_count, print_fit, print_html, print_image)
from plot_3d import html_path, save_line_plot


def fit_line_3d(data):
    """返回 (y 关于 x 的拟合, z 关于 x 的拟合)。"""
    x = data[:, :1]
    return fit_linear(x, data[:, 1]), fit_linear(x, data[:, 2])


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合空间直线")
    add_common_arguments(parser)
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    parser.add_argument("--z", help="z 的列名，默认第三列")
    args = parser.parse_args(argv)

    data, columns, skipped, (fit_y, fit_z), output = load_and_fit(
        args, [args.x, args.y, args.z], fit_line_3d
    )

    def predict(x):
        return np.column_stack([x, fit_y.predict(x[:, None]), fit_z.predict(x[:, None])])

    equation_y = format_equation(fit_y, "y", ["x"])
    equation_z = format_equation(fit_z, "z", ["x"])
    title = (f"{equation_y}    R² = {fit_y.r_squared:.4f}\n"
             f"{equation_z}    R² = {fit_z.r_squared:.4f}")
    save_line_plot(data, predict, title, columns, output)
    print_count(fit_y, skipped)
    print_fit(fit_y, equation_y, "ab")
    print_fit(fit_z, equation_z, "cd")
    print_image(output)
    print_html(html_path(output))


if __name__ == "__main__":
    main()

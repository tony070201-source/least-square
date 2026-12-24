"""从 Excel 读取三维数据，用最小二乘法拟合空间直线。

直线写成 y = a*x + b、z = c*x + d：x 每变一点，y 和 z 各按固定的比例变。
误差算在 y 和 z 上，所以两个方程可以分开拟合。

用法：
    python fit_line_3d.py examples/line_3d.xlsx
    python fit_line_3d.py 数据.xlsx --x 时间 --y 东西位置 --z 南北位置
"""

import argparse

import numpy as np

from fitting import EQUAL, ROBUST, fit_linear
from least_squares import (add_common_arguments, format_equation, friendly_errors, load_data,
                           output_path)
from plot_3d import save_line_plot
from results import finish, make_section


def fit_line_3d(data, weighting=EQUAL):
    """返回 (y 关于 x 的拟合, z 关于 x 的拟合)。"""
    x = data[:, :1]
    return fit_linear(x, data[:, 1], weighting), fit_linear(x, data[:, 2], weighting)


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合空间直线")
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列"), ("z", "默认第三列")])
    parser.add_argument("--robust", action="store_true", help="稳健拟合：自动降低离谱的点的影响")
    args = parser.parse_args(argv)

    data = load_data(args, [args.x, args.y, args.z])
    x, y, z = data.values.T
    fit_y, fit_z = fit_line_3d(data.values, ROBUST if args.robust else EQUAL)

    def predict(x):
        return np.column_stack([x, fit_y.predict(x[:, None]), fit_z.predict(x[:, None])])

    equation_y = format_equation(fit_y, "y", ["x"])
    equation_z = format_equation(fit_z, "z", ["x"])
    title = (f"{equation_y}    R² = {fit_y.r_squared:.4f}\n"
             f"{equation_z}    R² = {fit_z.r_squared:.4f}")
    output = output_path(args)
    chart = save_line_plot(data.values, predict, title, data.columns, output)
    sections = [
        make_section(equation_y, "ab", fit_y, data.columns[1], y - fit_y.residuals, x, show_p=True),
        make_section(equation_z, "cd", fit_z, data.columns[2], z - fit_z.residuals, x, show_p=True),
    ]
    finish(args, output, data, sections, [chart], x, data.columns[0])


if __name__ == "__main__":
    main()

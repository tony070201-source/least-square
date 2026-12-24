"""从 Excel 读取二维数据，用最小二乘法拟合直线 y = a*x + b。

用法：
    python fit_line.py examples/line_2d.xlsx
    python fit_line.py 数据.xlsx --x 温度 --y 长度 --sheet Sheet1
    python fit_line.py 数据.xlsx --yerr 误差       按每个点的测量误差加权
    python fit_line.py 数据.xlsx --xerr x误差 --yerr y误差    x 和 y 都有误差
    python fit_line.py 数据.xlsx --robust          数据里有离谱的点
    python fit_line.py 数据.xlsx --half-life 10    越新的数据越重要
"""

import argparse

from fitting import fit_linear
from least_squares import (add_common_arguments, add_weight_arguments, choose_weighting,
                           format_equation, friendly_errors, load_data, output_path)
from plot_2d import save_fit_plot
from results import finish, make_section


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合直线")
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列")])
    add_weight_arguments(parser, half_life=True, x_errors=True)
    args = parser.parse_args(argv)

    data = load_data(args, [args.x, args.y])
    x, y = data.values.T
    fit = fit_linear(x[:, None], y, choose_weighting(args, data))
    equation = format_equation(fit, "y", ["x"])
    output = output_path(args)
    chart = save_fit_plot(data, fit, equation, output)
    section = make_section(equation, "ab", fit, data.columns[1], y - fit.residuals, x, show_p=True)
    finish(args, output, data, [section], [chart], x, data.columns[0])


if __name__ == "__main__":
    main()

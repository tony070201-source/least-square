"""从 Excel 读取三维数据，用最小二乘法拟合平面 z = a*x + b*y + c。

用法：
    python fit_plane.py examples/plane_3d.xlsx
    python fit_plane.py 数据.xlsx --x 温度 --y 压力 --z 体积
"""

import argparse

from least_squares import (add_common_arguments, format_equation, load_and_fit, print_page,
                           print_report, source_name)
from plot_3d import save_surface_plot
from report import Section, report_path, save_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合平面")
    add_common_arguments(parser)
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    parser.add_argument("--z", help="z 的列名，默认第三列")
    args = parser.parse_args(argv)

    data, columns, skipped, fit, output = load_and_fit(args, [args.x, args.y, args.z])
    equation = format_equation(fit, "z", ["x", "y"])
    figure = save_surface_plot(
        data, fit.predict, f"{equation}    R² = {fit.r_squared:.4f}", columns, output,
        label="Least-squares plane", name="拟合平面",
    )
    save_report(output, source_name(args), figure, data, columns, skipped,
                [Section(equation, "abc", fit, 2, fit.predict(data[:, :2]))])
    print_report(fit, equation, skipped, output)
    print_page(report_path(output))


if __name__ == "__main__":
    main()

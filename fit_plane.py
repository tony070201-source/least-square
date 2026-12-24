"""从 Excel 读取三维数据，用最小二乘法拟合平面 z = a*x + b*y + c。

用法：
    python fit_plane.py examples/plane_3d.xlsx
    python fit_plane.py 数据.xlsx --x 温度 --y 压力 --z 体积
"""

import argparse

from fitting import fit_linear
from least_squares import (add_common_arguments, add_weight_arguments, choose_weighting,
                           format_equation, friendly_errors, load_data, output_path)
from plot_3d import save_surface_plot
from results import finish, make_section


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合平面")
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列"), ("z", "默认第三列")])
    add_weight_arguments(parser, target="z")
    args = parser.parse_args(argv)

    data = load_data(args, [args.x, args.y, args.z])
    z = data.values[:, 2]
    fit = fit_linear(data.values[:, :2], z, choose_weighting(args, data))
    equation = format_equation(fit, "z", ["x", "y"])
    output = output_path(args)
    chart = save_surface_plot(
        data.values, fit.predict, f"{equation}    R² = {fit.r_squared:.4f}", data.columns, output,
        label="Least-squares plane", name="拟合平面",
    )
    section = make_section(equation, "abc", fit, data.columns[2], z - fit.residuals, show_p=True)
    finish(args, output, data, [section], [chart])


if __name__ == "__main__":
    main()

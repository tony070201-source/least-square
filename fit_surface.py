"""从 Excel 读取三维数据，用最小二乘法拟合多项式曲面 z = f(x, y)。

用法：
    python fit_surface.py examples/surface_3d.xlsx
    python fit_surface.py 数据.xlsx --degree-x 4 --degree-y 1

默认 x 和 y 都是二次：z = a*x² + b*x*y + c*y² + d*x + e*y + f。
"""

import argparse

import numpy as np

from fitting import EQUAL, fit_linear
from least_squares import (add_common_arguments, add_weight_arguments, choose_weighting,
                           format_equation, friendly_errors, load_data, output_path)
from plot_3d import save_surface_plot
from results import finish, make_section

MAX_DEGREE = 4


def surface_terms(degree_x, degree_y):
    """列出曲面的各项 (i, j)，表示 x^i * y^j，不含常数项。

    总次数不超过 degree_x 和 degree_y 中较大的一个，避免多出很多高次交叉项。
    """
    if not (1 <= degree_x <= MAX_DEGREE and 1 <= degree_y <= MAX_DEGREE):
        raise ValueError(f"次数必须在 1 到 {MAX_DEGREE} 之间")
    highest = max(degree_x, degree_y)
    terms = [(i, j) for i in range(degree_x + 1) for j in range(degree_y + 1)
             if 0 < i + j <= highest]
    return sorted(terms, key=lambda term: (-sum(term), -term[0]))


def term_values(xy, terms):
    x, y = np.asarray(xy, dtype=float).T
    return np.column_stack([x**i * y**j for i, j in terms])


def term_name(term):
    powers = ["", "", "²", "³", "⁴"]
    return "".join(name + powers[power] for name, power in zip("xy", term) if power)


def fit_surface(data, degree_x=2, degree_y=2, weighting=EQUAL):
    terms = surface_terms(degree_x, degree_y)
    return fit_linear(term_values(data[:, :2], terms), data[:, 2], weighting)


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合曲面")
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列"), ("z", "默认第三列")])
    parser.add_argument("--degree-x", type=int, default=2, help="x 的最高次数，1 到 4，默认 2")
    parser.add_argument("--degree-y", type=int, default=2, help="y 的最高次数，1 到 4，默认 2")
    add_weight_arguments(parser, target="z")
    args = parser.parse_args(argv)

    data = load_data(args, [args.x, args.y, args.z])
    fit = fit_surface(data.values, args.degree_x, args.degree_y, choose_weighting(args, data))
    terms = surface_terms(args.degree_x, args.degree_y)
    names = [term_name(term) for term in terms]
    equation = format_equation(fit, "z", names)
    # 项数多时方程太长，图上只写 R²，完整方程看文字输出
    title = f"R² = {fit.r_squared:.4f}"
    if len(names) <= 5:
        title = f"{equation}    {title}"

    def predict(xy):
        return fit.predict(term_values(xy, terms))

    output = output_path(args)
    chart = save_surface_plot(data.values, predict, title, data.columns, output,
                              label="Least-squares surface", name="拟合曲面")
    labels = [f"{name} 的系数" for name in names] + ["常数项"]
    section = make_section(equation, labels, fit, data.columns[2],
                           data.values[:, 2] - fit.residuals, show_p=True)
    finish(args, output, data, [section], [chart])


if __name__ == "__main__":
    main()

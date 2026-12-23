"""从 Excel 读取三维数据，用最小二乘法拟合多项式曲面 z = f(x, y)。

用法：
    python fit_surface.py examples/surface_3d.xlsx
    python fit_surface.py 数据.xlsx --degree-x 4 --degree-y 1

默认 x 和 y 都是二次：z = a*x² + b*x*y + c*y² + d*x + e*y + f。
"""

import argparse

import numpy as np

from least_squares import (add_common_arguments, fit_linear, format_equation, load_and_fit,
                           print_page, print_report, source_name)
from plot_3d import save_surface_plot
from report import Section, report_path, save_report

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


def fit_surface(data, degree_x=2, degree_y=2):
    terms = surface_terms(degree_x, degree_y)
    return fit_linear(term_values(data[:, :2], terms), data[:, 2])


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合曲面")
    add_common_arguments(parser)
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    parser.add_argument("--z", help="z 的列名，默认第三列")
    parser.add_argument("--degree-x", type=int, default=2, help="x 的最高次数，1 到 4，默认 2")
    parser.add_argument("--degree-y", type=int, default=2, help="y 的最高次数，1 到 4，默认 2")
    args = parser.parse_args(argv)

    data, columns, skipped, fit, output = load_and_fit(
        args, [args.x, args.y, args.z],
        lambda data: fit_surface(data, args.degree_x, args.degree_y),
    )
    terms = surface_terms(args.degree_x, args.degree_y)
    names = [term_name(term) for term in terms]
    equation = format_equation(fit, "z", names)
    # 项数多时方程太长，图上只写 R²，完整方程看文字输出
    title = f"R² = {fit.r_squared:.4f}"
    if len(names) <= 5:
        title = f"{equation}    {title}"
    labels = [f"{name} 的系数" for name in names] + ["常数项"]

    def predict(xy):
        return fit.predict(term_values(xy, terms))

    figure = save_surface_plot(data, predict, title, columns, output,
                               label="Least-squares surface", name="拟合曲面")
    save_report(output, source_name(args), figure, data, columns, skipped,
                [Section(equation, labels, fit, 2, predict(data[:, :2]))])
    print_report(fit, equation, skipped, output, names=labels)
    print_page(report_path(output))


if __name__ == "__main__":
    main()

"""从 Excel 读取二维数据，用最小二乘法拟合曲线。

用法：
    python fit_curve.py examples/curve_poly.xlsx --model poly --degree 2
    python fit_curve.py examples/curve_exp.xlsx --model exp

可选的曲线（--model）：
    poly      多项式          y = a*x^n + b*x^(n-1) + ...，用 --degree 指定次数 n
    exp       指数            y = a * e^(b*x)
    expc      带常数项的指数  y = a * e^(b*x) + c，最后趋于稳定值 c
    power     幂函数          y = a * x^b，要求 x > 0
    log       对数            y = a * ln(x) + b，要求 x > 0
    sin       正弦            y = a * sin(b*x + c) + d
    gauss     高斯峰          y = a * exp(-(x-b)^2 / (2*c^2)) + d
    logistic  S 形            y = a / (1 + e^(-b*(x-c)))，最后趋于 a

不知道选哪种时，用 compare_models.py 自动比较。
"""

import argparse

from curves import MAX_DEGREE, MODELS, derived_values, fit_curve, format_curve
from least_squares import (add_common_arguments, add_weight_arguments, choose_weighting,
                           friendly_errors, load_data, output_path)
from plot_2d import save_fit_plot
from results import finish, make_section


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列")])
    parser.add_argument("--model", choices=MODELS, default="poly", help="曲线类型，默认 poly")
    parser.add_argument("--degree", type=int, default=2, choices=range(1, MAX_DEGREE + 1),
                        help="多项式次数，默认 2")
    add_weight_arguments(parser, half_life=True)
    args = parser.parse_args(argv)

    data = load_data(args, [args.x, args.y])
    x, y = data.values.T
    fit = fit_curve(x, y, args.model, args.degree, choose_weighting(args, data))
    equation = format_curve(fit.params, args.model)
    output = output_path(args)
    chart = save_fit_plot(data, fit, equation, output,
                          label="Least-squares curve", name="拟合曲线")
    section = make_section(
        equation, "abcdefg", fit, data.columns[1], y - fit.residuals, x,
        derived=derived_values(fit, args.model), show_p=args.model in ("poly", "log"),
    )
    finish(args, output, data, [section], [chart], x, data.columns[0])


if __name__ == "__main__":
    main()

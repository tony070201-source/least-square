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

自己输入公式：
    python fit_curve.py 数据.xlsx --formula "a*exp(-b*x) + c"
    python fit_curve.py 数据.xlsx --formula "a*sin(b*x) + c" --start a=1,b=2,c=0

不知道选哪种时，用 compare_models.py 自动比较。
"""

import argparse

from curves import MAX_DEGREE, MODELS, derived_values, fit_curve, format_curve
from formula import Formula, fit_formula, parse_start
from least_squares import (add_common_arguments, add_weight_arguments, choose_weighting,
                           friendly_errors, load_data, output_path)
from plot_2d import save_fit_plot
from results import finish, make_section


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列")])
    parser.add_argument("--model", choices=MODELS, help="曲线类型，默认 poly")
    parser.add_argument("--degree", type=int, default=2, choices=range(1, MAX_DEGREE + 1),
                        help="多项式次数，默认 2")
    parser.add_argument("--formula", metavar="公式", help="自己输入公式，用 x 和参数 a、b、c……")
    parser.add_argument("--start", metavar="a=1,b=2", help="公式里各参数的起点，默认自动寻找")
    add_weight_arguments(parser, half_life=True, x_errors=True)
    args = parser.parse_args(argv)
    if args.formula and args.model:
        parser.error("--formula 和 --model 只能用一个")
    if args.start and not args.formula:
        parser.error("--start 要和 --formula 一起用")

    data = load_data(args, [args.x, args.y])
    x, y = data.values.T
    weighting = choose_weighting(args, data)
    if args.formula:
        formula = Formula(args.formula)
        start = parse_start(args.start, formula.names) if args.start else None
        fit = fit_formula(x, y, formula, weighting, start)
        equation, names, derived, show_p = formula.format(fit.params), formula.names, [], False
    else:
        model = args.model or "poly"
        fit = fit_curve(x, y, model, args.degree, weighting)
        equation, names = format_curve(fit.params, model), "abcdefg"
        derived, show_p = derived_values(fit, model), model in ("poly", "log")
    output = output_path(args)
    chart = save_fit_plot(data, fit, equation, output,
                          label="Least-squares curve", name="拟合曲线")
    section = make_section(
        equation, names, fit, data.columns[1], y - fit.residuals, x, derived=derived, show_p=show_p,
    )
    finish(args, output, data, [section], [chart], x, data.columns[0])


if __name__ == "__main__":
    main()

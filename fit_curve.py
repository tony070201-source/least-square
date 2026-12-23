"""从 Excel 读取二维数据，用最小二乘法拟合曲线。

用法：
    python fit_curve.py examples/curve_poly.xlsx --model poly --degree 2
    python fit_curve.py examples/curve_exp.xlsx --model exp

可选的曲线（--model）：
    poly   多项式  y = a*x^n + b*x^(n-1) + ...，用 --degree 指定次数 n
    exp    指数    y = a * e^(b*x)
    power  幂函数  y = a * x^b，要求 x > 0
    log    对数    y = a * ln(x) + b，要求 x > 0
"""

import argparse
from typing import Callable, NamedTuple

import numpy as np
from scipy.optimize import curve_fit

from fit_line import save_plot
from least_squares import (add_common_arguments, load_and_fit, print_page, print_report,
                           signed, source_name, t_value)
from report import Section, report_path, save_report

MODELS = ("poly", "exp", "power", "log")
MAX_DEGREE = 6


class CurveFit(NamedTuple):
    params: np.ndarray  # 方程里的 a、b、c……
    errors: np.ndarray  # 各参数的标准误差
    residual_std: float
    r_squared: float
    dof: int
    function: Callable  # 由 x 算出拟合值
    gradient: Callable  # 拟合值对内部参数的导数
    cov: np.ndarray  # 内部参数的协方差矩阵

    @property
    def t_value(self):
        return t_value(self.dof)

    def predict(self, x):
        return self.function(np.ravel(x))

    def mean_error(self, x):
        g = self.gradient(np.ravel(x))
        return np.sqrt(np.sum((g @ self.cov) * g, axis=1))


def fit_curve(x, y, model="poly", degree=2):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if model not in MODELS:
        raise ValueError(f"不认识的曲线类型：{model}")
    if x.shape != y.shape:
        raise ValueError("x 和 y 的数据个数必须相同")
    if model == "poly" and not 1 <= degree <= MAX_DEGREE:
        raise ValueError(f"多项式次数必须在 1 到 {MAX_DEGREE} 之间")
    if model in ("power", "log") and np.any(x <= 0):
        raise ValueError("幂函数和对数拟合要求所有 x 都大于 0")
    count = degree + 1 if model == "poly" else 2
    if len(np.unique(x)) < count:
        raise ValueError(f"至少需要 {count} 个 x 不同的有效数据点")

    # 对数是 ln(x) 的一次多项式；幂函数是 ln(x) 的指数函数
    transform = np.log if model in ("power", "log") else np.asarray
    t = transform(x)
    # 计算时用缩放到 [-1, 1] 附近的 u，避免 x 很大（比如年份）时损失精度
    center = t.mean()
    scale = np.abs(t - center).max()

    def to_u(values):
        return (transform(values) - center) / scale

    if model in ("poly", "log"):
        inner, function, gradient = _fit_polynomial(to_u, x, y, count - 1)
        # 把 u 的多项式展开成原来变量的多项式
        to_params = np.zeros((count, count))
        for column in range(count):
            power = count - 1 - column
            to_params[column:, column] = np.atleast_1d(np.poly([center] * power)) / scale**power
        params = to_params @ inner
    else:
        inner, function, gradient = _fit_exponential(to_u, x, y)
        amplitude, rate = inner
        with np.errstate(over="ignore", under="ignore"):
            shift = np.exp(-rate * center / scale)
        if not np.isfinite(shift) or shift == 0:
            raise ValueError("x 离 0 太远，系数 a 超出了能表示的范围，请先把 x 减去一个起点再拟合")
        params = np.array([amplitude * shift, rate / scale])
        to_params = np.array([[shift, -amplitude * shift * center / scale], [0, 1 / scale]])

    dof = len(x) - count
    residual = np.sum((y - function(x)) ** 2)
    total = np.sum((y - y.mean()) ** 2)
    variance = residual / dof if dof > 0 else float("nan")
    # QR 分解求 (J^T J)^-1，比直接求逆更准确
    r = np.linalg.qr(gradient(x), mode="r")
    if np.linalg.matrix_rank(r) < count:
        raise ValueError("这些数据无法确定曲线的全部参数，请换一种曲线")
    root = np.linalg.inv(r)
    cov = variance * (root @ root.T)
    return CurveFit(
        params=params,
        errors=np.sqrt(np.diag(to_params @ cov @ to_params.T)),
        residual_std=float(np.sqrt(variance)),
        r_squared=float(1 - residual / total) if total > 0 else float("nan"),
        dof=dof,
        function=function,
        gradient=gradient,
        cov=cov,
    )


def _fit_polynomial(to_u, x, y, degree):
    def gradient(values):
        return np.vander(to_u(values), degree + 1)

    inner = np.linalg.lstsq(gradient(x), y)[0]
    return inner, lambda values: gradient(values) @ inner, gradient


def _fit_exponential(to_u, x, y):
    """直接让 y 的误差平方和最小，而不是先取对数再拟合直线。"""
    u = to_u(x)

    def curve(u, amplitude, rate):
        return amplitude * np.exp(rate * u)

    # 给定 rate 时最好的 amplitude 有公式，所以先扫一遍 rate 找到合适的起点
    rates = np.geomspace(0.01, 50, 200)
    rates = np.concatenate([-rates, rates])
    basis = np.exp(np.outer(rates, u))
    amplitudes = basis @ y / np.sum(basis**2, axis=1)
    errors = np.sum((y - amplitudes[:, None] * basis) ** 2, axis=1)
    best = np.argmin(errors)
    start = (amplitudes[best], rates[best])
    if start[0] == 0:
        raise ValueError("y 全部是 0，无法确定曲线")
    try:
        inner, _ = curve_fit(curve, u, y, p0=start)
    except RuntimeError:
        raise ValueError("拟合没有收敛，这些数据可能不适合这种曲线") from None

    def gradient(values):
        u = to_u(values)
        growth = np.exp(inner[1] * u)
        return np.column_stack([growth, inner[0] * u * growth])

    return inner, lambda values: curve(to_u(values), *inner), gradient


def format_curve(params, model):
    if model == "exp":
        return f"y = {params[0]:.4g}·e^({params[1]:.4g}x)"
    if model == "power":
        return f"y = {params[0]:.4g}·x^({params[1]:.4g})"
    if model == "log":
        return f"y = {params[0]:.4g}·ln(x) {signed(params[1])}"
    degree = len(params) - 1
    names = ["", "x"] + [f"x{digit}" for digit in "²³⁴⁵⁶"]
    text = f"y = {params[0]:.4g}{names[degree]}"
    for i, value in enumerate(params[1:], start=1):
        text += f" {signed(value)}{names[degree - i]}"
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合曲线")
    add_common_arguments(parser)
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    parser.add_argument("--model", choices=MODELS, default="poly",
                        help="曲线类型：poly 多项式（默认）、exp 指数、power 幂函数、log 对数")
    parser.add_argument("--degree", type=int, default=2, help="多项式次数，默认 2")
    args = parser.parse_args(argv)

    data, columns, skipped, fit, output = load_and_fit(
        args, [args.x, args.y],
        lambda data: fit_curve(*data.T, args.model, args.degree),
    )
    equation = format_curve(fit.params, args.model)
    figure = save_plot(data, fit, equation, columns, output,
                       label="Least-squares curve", name="拟合曲线")
    save_report(output, source_name(args), figure, data, columns, skipped,
                [Section(equation, "abcdefg", fit, 1, fit.predict(data[:, 0]))])
    print_report(fit, equation, skipped, output)
    print_page(report_path(output))


if __name__ == "__main__":
    main()

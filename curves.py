"""各种曲线的公式、起点和参数换算。"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from fitting import EQUAL, fit_general, solve_nonlinear

MAX_DEGREE = 6


@dataclass(frozen=True)
class Curve:
    """一种非线性曲线。

    曲线写成 c1·f1(u) + c2·f2(u) + …，u 是缩放到 -1 到 1 的 x。basis 由形状参数
    （比如增长快慢、峰的位置）算出 f1、f2……，这样给定形状后，系数 c 可以直接求出，
    只需要在 grid 里找合适的形状作为起点。
    """

    title: str
    count: int
    basis: Callable  # basis(u, 形状参数) -> 每列一个 f
    grid: Callable  # grid(u) -> 形状参数的候选值，每行一组
    to_params: Callable  # to_params(系数, 形状, 中心, 缩放) -> (a、b、c……, 导数矩阵)
    check: Callable | None = None  # 结果不可信时抛出 ValueError
    log_x: bool = False
    searches: bool = False  # 是否要在很多位置（或频率）里挑一个


def _exponential(u, shape):
    return np.exp(shape[0] * u)[:, None]


def _exponential_params(linear, shape, center, scale):
    amplitude, rate = linear[0], shape[0]
    with np.errstate(over="ignore", under="ignore"):
        shift = np.exp(-rate * center / scale)
    if not np.isfinite(shift) or shift == 0:
        raise ValueError("x 离 0 太远，系数 a 超出了能表示的范围，请先把 x 减去一个起点再拟合")
    rest = list(linear[1:])
    params = np.array([amplitude * shift, rate / scale, *rest])
    change = np.zeros((len(params), len(params)))  # 列的顺序：系数在前，形状在后
    change[0, 0] = shift
    change[0, -1] = -amplitude * shift * center / scale
    change[1, -1] = 1 / scale
    if rest:
        change[2, 1] = 1
    return params, change


def _rates(low, high, number):
    rates = np.geomspace(low, high, number)
    return np.concatenate([-rates, rates])[:, None]


def _offset_check(shape):
    if abs(shape[0]) < 0.05:
        raise ValueError("数据几乎是一条直线，看不出指数的弯曲")


def _sine(u, shape):
    return np.column_stack([np.sin(shape[0] * u), np.cos(shape[0] * u), np.ones(len(u))])


def _sine_grid(u):
    # 从半个周期开始找；每个周期至少要有 4 个点，否则太快的波动看不出来
    cycles = max(len(np.unique(u)) / 4, 1)
    highest = min(np.pi * cycles, 1500)
    return np.arange(np.pi / 2, highest + 0.3, 0.3)[:, None]


def _sine_params(linear, shape, center, scale):
    s, c, offset = linear
    speed = shape[0]
    if speed < 0:
        s, speed = -s, -speed
    sign = np.sign(shape[0])
    amplitude = np.hypot(s, c)
    if amplitude == 0:
        raise ValueError("看不出周期变化")
    phase = np.arctan2(c, s) - speed * center / scale
    params = np.array([amplitude, speed / scale, (phase + np.pi) % (2 * np.pi) - np.pi, offset])
    change = np.array([
        [sign * s / amplitude, c / amplitude, 0, 0],
        [0, 0, 0, sign / scale],
        [-sign * c / amplitude**2, s / amplitude**2, 0, -sign * center / scale],
        [0, 0, 1, 0],
    ])
    return params, change


def _sine_check(shape):
    if abs(shape[0]) < np.pi / 2:
        raise ValueError("数据不到半个周期，无法确定周期")


def _gauss(u, shape):
    middle, width = shape
    return np.column_stack([np.exp(-((u - middle) ** 2) / (2 * width**2)), np.ones(len(u))])


def _gauss_grid(u):
    # 峰至少要和点的间隔一样宽，否则一个离谱的点也会被当成峰
    widths = np.geomspace(2 / len(np.unique(u)), 1, 12)
    middles = np.linspace(-1, 1, max(25, min(len(np.unique(u)), 80)))
    return np.array([(middle, width) for middle in middles for width in widths])


def _gauss_params(linear, shape, center, scale):
    middle, width = shape
    params = np.array([linear[0], center + scale * middle, scale * abs(width), linear[1]])
    change = np.array([
        [1, 0, 0, 0], [0, 0, scale, 0], [0, 0, 0, scale * np.sign(width)], [0, 1, 0, 0],
    ])
    return params, change


def _gauss_check(shape):
    if abs(shape[0]) > 1 or abs(shape[1]) > 1.5:
        raise ValueError("数据里看不到完整的峰")


def _logistic(u, shape):
    rate, middle = shape
    return (1 / (1 + np.exp(-rate * (u - middle))))[:, None]


def _logistic_grid(u):
    return np.array([(rate, middle) for rate in _rates(0.5, 50, 15)[:, 0]
                     for middle in np.linspace(-1, 1, 15)])


def _logistic_params(linear, shape, center, scale):
    rate, middle = shape
    params = np.array([linear[0], rate / scale, center + scale * middle])
    return params, np.diag([1, 1 / scale, scale])


def _logistic_check(shape):
    if abs(shape[1]) > 1:
        raise ValueError("数据里看不到 S 形中间的转折点")


CURVES = {
    "exp": Curve("指数", 2, _exponential, lambda u: _rates(0.01, 50, 200), _exponential_params),
    "power": Curve("幂函数", 2, _exponential, lambda u: _rates(0.01, 50, 200),
                   _exponential_params, log_x=True),
    "expc": Curve(
        "带常数项的指数", 3,
        lambda u, shape: np.column_stack([np.exp(shape[0] * u), np.ones(len(u))]),
        lambda u: _rates(0.05, 50, 80), _exponential_params, _offset_check,
    ),
    "sin": Curve("正弦", 4, _sine, _sine_grid, _sine_params, _sine_check, searches=True),
    "gauss": Curve("高斯峰", 4, _gauss, _gauss_grid, _gauss_params, _gauss_check,
                   searches=True),
    "logistic": Curve("S 形（Logistic）", 3, _logistic, _logistic_grid, _logistic_params,
                      _logistic_check),
}
MODELS = ("poly", "exp", "power", "log", "expc", "sin", "gauss", "logistic")


def curve_title(model, degree=2):
    if model == "log":
        return "对数"
    if model == "poly":
        return {0: "常数（x 没有影响）", 1: "直线"}.get(degree, f"{degree} 次多项式")
    return CURVES[model].title


def fit_curve(x, y, model="poly", degree=2, weighting=EQUAL):
    fit, _ = prepare_curve(x, y, model, degree, weighting)
    return fit


def prepare_curve(x, y, model="poly", degree=2, weighting=EQUAL):
    """返回 (拟合结果, refit)。refit(权重) 用新的权重重新拟合，返回所有点的拟合值。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if model not in MODELS:
        raise ValueError(f"不认识的曲线类型：{model}")
    if x.shape != y.shape:
        raise ValueError("x 和 y 的数据个数必须相同")
    if model == "poly" and not 0 <= degree <= MAX_DEGREE:
        raise ValueError(f"多项式次数必须在 1 到 {MAX_DEGREE} 之间")
    log_x = model in ("log", "power")
    if log_x and np.any(x <= 0):
        raise ValueError("幂函数和对数拟合要求所有 x 都大于 0")
    count = {"poly": degree + 1, "log": 2}.get(model) or CURVES[model].count
    if len(np.unique(x)) < count:
        raise ValueError(f"至少需要 {count} 个 x 不同的有效数据点")

    # 对数是 ln(x) 的一次多项式；幂函数是 ln(x) 的指数函数
    transform = np.log if log_x else np.asarray
    t = transform(x)
    # 计算时用缩放到 [-1, 1] 附近的 u，避免 x 很大（比如年份）时损失精度
    center = t.mean()
    scale = np.abs(t - center).max() or 1.0

    def to_u(values):
        return (transform(np.ravel(values).astype(float)) - center) / scale

    if model in ("poly", "log"):
        parts = _polynomial(to_u, x, y, count, center, scale)
    else:
        parts = _nonlinear(CURVES[model], to_u, x, y, center, scale)
    solve, evaluate, jacobian, to_params = parts
    fit = fit_general(solve, evaluate, jacobian, to_params, x, y, weighting,
                      "这些数据无法确定曲线的全部参数，请换一种曲线")

    start = solve(fit.weights, None)
    return fit, lambda weights: evaluate(x, solve(weights, start))


def _polynomial(to_u, x, y, count, center, scale):
    def design(values, _inner=None):
        return np.vander(to_u(values), count)

    matrix = design(x)

    def solve(weights, _start):
        root = np.sqrt(weights)
        return np.linalg.lstsq(matrix * root[:, None], y * root)[0]

    # 把 u 的多项式展开成原来变量的多项式
    change = np.zeros((count, count))
    for column in range(count):
        power = count - 1 - column
        change[column:, column] = np.atleast_1d(np.poly([center] * power)) / scale**power
    return solve, lambda values, inner: design(values) @ inner, design, \
        lambda inner: (change @ inner, change)


def _nonlinear(curve, to_u, x, y, center, scale):
    """直接让 y 的误差平方和最小，而不是先取对数再拟合直线。"""
    u = to_u(x)
    shapes = curve.grid(u)
    linear_count = curve.count - shapes.shape[1]

    def from_u(u, inner):
        with np.errstate(over="ignore", invalid="ignore"):
            return curve.basis(u, inner[linear_count:]) @ inner[:linear_count]

    def evaluate(values, inner):
        return from_u(to_u(values), inner)

    def jacobian(values, inner):
        # 复数步长求导：没有相减的误差，结果和手工推导的公式一样准
        u = to_u(values)
        step = 1e-30
        columns = []
        for i in range(len(inner)):
            shifted = inner.astype(complex)
            shifted[i] += 1j * step
            columns.append(from_u(u, shifted).imag / step)
        return np.column_stack(columns)

    def starts(weights):
        root = np.sqrt(weights)
        found = []
        for shape in shapes:
            matrix = curve.basis(u, shape) * root[:, None]
            size = np.linalg.norm(matrix, axis=0)
            if np.any(size == 0) or not np.all(np.isfinite(size)):
                continue
            linear = np.linalg.lstsq(matrix / size, y * root)[0] / size
            error = np.sum((matrix @ linear - y * root) ** 2)
            found.append((error, [*linear, *shape]))
        found.sort(key=lambda item: item[0])
        return [np.array(start) for _, start in found[:4]]

    def solve(weights, start):
        if not np.any(y):
            raise ValueError("y 全部是 0，无法确定曲线")
        inner = solve_nonlinear(evaluate, jacobian, x, y, weights,
                                starts(weights) if start is None else [start])
        if curve.check:
            curve.check(inner[linear_count:])
        if curve.basis is _gauss and abs(inner[-1]) < 2 / len(np.unique(u)):
            raise ValueError("峰太窄，里面没有几个点，分不清是峰还是误差")
        return inner

    def to_params(inner):
        return curve.to_params(inner[:linear_count], inner[linear_count:], center, scale)

    return solve, evaluate, jacobian, to_params


def signed(value):
    """写成方程中间的一项，比如 "+ 3" 或 "- 3"。"""
    return f"{'-' if value < 0 else '+'} {abs(value):.4g}"


def format_curve(params, model):
    p = [f"{value:.4g}" for value in params]
    if model == "exp":
        return f"y = {p[0]}·e^({p[1]}x)"
    if model == "power":
        return f"y = {p[0]}·x^({p[1]})"
    if model == "log":
        return f"y = {p[0]}·ln(x) {signed(params[1])}"
    if model == "expc":
        return f"y = {p[0]}·e^({p[1]}x) {signed(params[2])}"
    if model == "sin":
        return f"y = {p[0]}·sin({p[1]}x {signed(params[2])}) {signed(params[3])}"
    if model == "gauss":
        return f"y = {p[0]}·exp(-(x {signed(-params[1])})²/(2·{p[2]}²)) {signed(params[3])}"
    if model == "logistic":
        return f"y = {p[0]}/(1 + e^(-({p[1]})·(x {signed(-params[2])})))"
    degree = len(params) - 1
    names = ["", "x"] + [f"x{digit}" for digit in "²³⁴⁵⁶"]
    text = f"y = {p[0]}{names[degree]}"
    for i, value in enumerate(params[1:], start=1):
        text += f" {signed(value)}{names[degree - i]}"
    return text


def derived_values(fit, model):
    """由参数换算出的常用量：[(名称, 数值, 标准误差)]。"""
    if model in ("exp", "expc"):
        rate, error = fit.params[1], fit.errors[1]
        name = "半衰期 ln2/|b|" if rate < 0 else "翻倍时间 ln2/b"
        rows = [(name, np.log(2) / abs(rate), np.log(2) * error / rate**2)]
        if model == "expc":
            rows.append(("时间常数 1/|b|", 1 / abs(rate), error / rate**2))
        return rows
    if model == "sin":
        speed, error = fit.params[1], fit.errors[1]
        return [("周期 2π/b", 2 * np.pi / speed, 2 * np.pi * error / speed**2)]
    if model == "gauss":
        ratio = 2 * np.sqrt(2 * np.log(2))
        return [("半高宽 2.355c", ratio * fit.params[2], ratio * fit.errors[2])]
    return []

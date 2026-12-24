"""所有拟合共用的计算：加权最小二乘、稳健拟合和不确定度。"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

CONFIDENCE = 0.95
HUBER = 1.345  # 误差服从正态分布时，稳健拟合仍有 95% 的效率


@dataclass(frozen=True)
class Weighting:
    """每个数据点占多大的比重。

    equal   所有点一样重要（普通最小二乘）
    errors  已知每个点的测量误差 σ，权重是 1/σ²
    decay   越旧的数据权重越小，每过一个半衰期减半
    robust  离谱的点自动降低权重（Huber 方法）
    """

    kind: str = "equal"
    weights: np.ndarray | None = None
    x_errors: np.ndarray | None = None  # x 也有测量误差时才用

    @classmethod
    def from_errors(cls, sigma, x_sigma=None):
        sigma = np.asarray(sigma, dtype=float)
        if x_sigma is not None:
            x_sigma = np.asarray(x_sigma, dtype=float)
        if np.any(sigma <= 0) or (x_sigma is not None and np.any(x_sigma <= 0)):
            raise ValueError("测量误差必须都大于 0")
        return cls("errors", 1 / sigma**2, x_sigma)

    @classmethod
    def from_half_life(cls, x, half_life):
        if not half_life > 0:
            raise ValueError("半衰期必须大于 0")
        x = np.asarray(x, dtype=float)
        return cls("decay", 0.5 ** ((x.max() - x) / half_life))


EQUAL = Weighting()
ROBUST = Weighting("robust")


@dataclass(frozen=True)
class Fit:
    params: np.ndarray  # 方程里的 a、b、c……
    param_cov: np.ndarray  # 这些参数的协方差矩阵
    residual_std: float
    r_squared: float
    dof: float  # 自由度；时间衰减加权时是等效值，不一定是整数
    quantile: float  # 标准误差乘以它，就是 95% 置信区间的半宽
    weights: np.ndarray
    weighting: str
    orthogonal: bool  # x 是否也有误差
    leverage: np.ndarray  # 每个点对拟合结果的影响力，0 到 1
    residuals: np.ndarray
    scaled: np.ndarray  # 残差除以误差大小
    aicc: float
    function: Callable  # 由 x 算出拟合值
    gradient: Callable  # 拟合值对内部参数的导数
    inner_cov: np.ndarray  # 内部参数的协方差矩阵

    @property
    def errors(self):
        """各参数的标准误差。"""
        return np.sqrt(np.diag(self.param_cov))

    @property
    def has_errors(self):
        return bool(np.isfinite(self.quantile))

    @property
    def slopes(self):
        return self.params[:-1]

    @property
    def intercept(self):
        return self.params[-1]

    @property
    def count(self):
        return len(self.residuals)

    @property
    def chi2_reduced(self):
        """χ²/自由度。测量误差估计得合适时接近 1。"""
        return float(np.sum(self.scaled**2) / self.dof)

    @property
    def p_values(self):
        """检验“这个参数其实是 0”的 p 值。"""
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.abs(self.params / self.errors)
        return 2 * (stats.norm.sf(t) if self.weighting == "errors" else stats.t.sf(t, self.dof))

    @property
    def standard_residuals(self):
        """标准化残差：大约 95% 的点应该在 -2 到 2 之间。"""
        # 影响力接近 1 的点几乎决定了拟合结果，残差总是 0，不能说明问题
        room = np.where(self.leverage < 1 - 1e-9, 1 - self.leverage, np.nan)
        return self.scaled / np.sqrt(room)

    def predict(self, x):
        return self.function(x)

    def mean_error(self, x):
        """拟合值在 x 处的标准误差，用来画置信带。"""
        g = self.gradient(x)
        return np.sqrt(np.sum((g @ self.inner_cov) * g, axis=1))


def fit_general(solve, evaluate, jacobian, to_params, x, y, weighting=EQUAL,
                singular="这些数据无法确定全部参数"):
    """拟合的主流程，直线、平面和各种曲线都用它。

    solve(w, start) 求出内部参数；evaluate(x, 内部参数) 算拟合值；jacobian(x, 内部参数)
    是导数；to_params(内部参数) 返回 (方程里的参数, 换算的导数矩阵)。
    内部参数是为了计算准确而选的，比如先把 x 缩放到 -1 到 1。
    """
    n = len(y)
    weights = np.ones(n) if weighting.weights is None else weighting.weights
    inner = solve(weights, None)
    scale = None
    if weighting.kind == "robust":
        inner, weights, scale = _solve_robust(solve, evaluate, x, y, inner)

    at = x  # 在哪里求导数；x 有误差时是估计出的真实 x
    if weighting.x_errors is not None:
        inner, weights, at, scaled = _solve_orthogonal(
            evaluate, jacobian, x, y, inner, weighting.x_errors, 1 / np.sqrt(weights))

    residuals = y - evaluate(x, inner)
    estimate = _uncertainty(jacobian(at, inner), residuals, weights, weighting.kind, scale, singular)
    if weighting.kind != "errors":
        with np.errstate(divide="ignore", invalid="ignore"):  # 完全吻合时误差是 0
            scaled = residuals / estimate["std"]
    elif weighting.x_errors is None:
        scaled = residuals * np.sqrt(weights)
    params, change = to_params(inner)
    # 稳健拟合的 R² 仍按所有点一样重要来算，离谱的点会让它变小
    r_weights = np.ones(n) if weighting.kind == "robust" else weights
    center = np.average(y, weights=r_weights)
    total = np.sum(r_weights * (y - center) ** 2)
    unexplained = np.sum(r_weights * residuals**2)
    return Fit(
        params=params,
        param_cov=change @ estimate["cov"] @ change.T,
        residual_std=estimate["std"],
        # 因变量全部相同时 R² 没有定义
        r_squared=float(1 - unexplained / total) if total > 0 else float("nan"),
        dof=estimate["dof"],
        quantile=estimate["quantile"],
        weights=weights,
        weighting=weighting.kind,
        orthogonal=weighting.x_errors is not None,
        leverage=estimate["leverage"],
        residuals=residuals,
        scaled=scaled,
        aicc=_aicc(n, len(inner), np.sum(scaled**2) if weighting.kind == "errors" else unexplained,
                   total, weighting.kind),
        function=lambda values: evaluate(values, inner),
        gradient=lambda values: jacobian(values, inner),
        inner_cov=estimate["cov"],
    )


def _solve_robust(solve, evaluate, x, y, inner):
    """反复拟合，每次把离得远的点的权重调低，直到结果不再变化。"""
    fitted = evaluate(x, inner)
    spread = np.ptp(y) or 1.0
    for _ in range(200):
        residuals = y - fitted
        # 用中位数估计误差大小，不受离谱的点影响
        scale = max(np.median(np.abs(residuals)) / stats.norm.ppf(0.75), 1e-12 * spread)
        weights = np.minimum(1, HUBER / np.maximum(np.abs(residuals) / scale, 1e-300))
        inner = solve(weights, inner)
        previous, fitted = fitted, evaluate(x, inner)
        if np.max(np.abs(fitted - previous)) < 1e-9 * spread:
            break
    return inner, weights, scale


def _solve_orthogonal(evaluate, jacobian, x, y, inner, x_sigma, y_sigma):
    """正交距离回归：x 和 y 都有误差，让 Σ(Δx²/σx² + Δy²/σy²) 最小。

    给定参数后，先为每个点找出最可能的真实 x，再调整参数，如此反复。
    返回 (参数, 等效权重, 真实 x 的估计值, 每个点到曲线的带符号距离)。
    """
    def slope(at, p):
        return evaluate(at + 1e-30j, p).imag / 1e-30  # 复数步长求导

    def closest(p):
        shift = np.zeros(len(y))
        cost = ((evaluate(x, p) - y) / y_sigma) ** 2
        active = np.isfinite(cost)
        for _ in range(100):
            at = x + shift.reshape(x.shape)
            steep = slope(at, p)
            target = x_sigma**2 * steep * (y - evaluate(at, p) + steep * shift) / (
                y_sigma**2 + x_sigma**2 * steep**2)
            step = np.where(np.isfinite(target), target - shift, 0)
            for _ in range(30):  # 走得太远、距离反而变大的点，把步子减半
                trial = shift + step
                new = ((evaluate(x + trial.reshape(x.shape), p) - y) / y_sigma) ** 2 \
                    + (trial / x_sigma) ** 2
                worse = active & ~(new <= cost * (1 + 1e-14) + 1e-300)
                if not worse.any():
                    break
                step = np.where(worse, step / 2, step)
            step = np.where(worse, 0, step)
            shift = shift + step
            cost = np.where(worse, cost, new)
            if np.all(np.abs(step) <= 1e-11 * x_sigma):
                break
        at = x + shift.reshape(x.shape)
        weights = 1 / (y_sigma**2 + (x_sigma * slope(at, p)) ** 2)
        return at, weights, (y - evaluate(at, p)) / (y_sigma**2 * np.sqrt(weights))

    def cost(p):
        return -closest(p)[2]

    def derivative(p):
        at, weights, _ = closest(p)
        return jacobian(at, p) * np.sqrt(weights)[:, None]

    with np.errstate(all="ignore"):
        try:
            result = least_squares(cost, inner, jac=derivative, method="lm", x_scale="jac",
                                   xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=500)
        except (ValueError, np.linalg.LinAlgError):
            result = None
        if result is None or result.status <= 0:
            raise ValueError("拟合没有收敛，请检查 x 和 y 的测量误差是否合理")
        return result.x, *(closest(result.x)[i] for i in (1, 0, 2))


def _uncertainty(jacobian, residuals, weights, kind, scale, singular):
    n, count = jacobian.shape
    root = np.sqrt(np.ones(n) if kind == "robust" else weights)
    size = np.linalg.norm(jacobian * root[:, None], axis=0)
    if np.any(size == 0) or not np.all(np.isfinite(size)):
        raise ValueError(singular)
    q, r = np.linalg.qr(jacobian * root[:, None] / size)
    if np.linalg.cond(r) > 1e9:
        raise ValueError(singular)
    inverse = np.linalg.inv(r) / size[:, None]
    bread = inverse @ inverse.T  # (JᵀWJ)⁻¹
    leverage = np.sum(q**2, axis=1)
    dof = n - count
    # 点数刚好等于参数个数时，没有多余的数据来估计误差
    nan = float("nan")
    std = float(np.sqrt(np.sum(residuals**2) / dof)) if dof > 0 else nan

    if kind == "errors":
        cov = bread
        quantile = stats.norm.ppf((1 + CONFIDENCE) / 2)
    else:
        if kind == "decay":
            # 假设每个点的误差一样大，权重只表示我们更看重新数据
            middle = (jacobian.T * weights**2) @ jacobian
            dof = float(np.sum(weights) ** 2 / np.sum(weights**2) - count)
            if dof <= 0:
                raise ValueError("半衰期太短，有效的数据点不够，请把半衰期调大")
            variance = np.sum(weights * residuals**2) / (weights.sum() - np.trace(bread @ middle))
            std = float(np.sqrt(variance))
            cov = variance * bread @ middle @ bread
        elif kind == "robust" and dof > 0:
            std = float(scale)
            ratio = residuals / scale
            inside = np.abs(ratio) <= HUBER
            share = inside.mean()
            correction = 1 + count / n * inside.var() / share**2
            clipped = np.clip(ratio, -HUBER, HUBER)
            cov = (correction**2 * np.sum(clipped**2) / dof * scale**2 / share**2) * bread
        else:
            cov = std**2 * bread
        quantile = stats.t.ppf((1 + CONFIDENCE) / 2, dof) if dof > 0 else nan
    return {"cov": cov, "std": std, "dof": dof, "quantile": float(quantile), "leverage": leverage}


def _aicc(n, count, unexplained, total, kind):
    """小样本修正的 AIC：拟合得越好越小，参数越多越大。只能比较同一份数据的不同模型。"""
    if kind not in ("equal", "errors"):
        return float("nan")
    k = count if kind == "errors" else count + 1  # 误差大小未知时，它也算一个参数
    if n - k - 1 <= 0:
        return float("nan")
    if kind == "errors":
        misfit = unexplained
    else:
        # 完全吻合时误差是 0，取对数前先给一个很小的下限
        misfit = n * np.log(max(unexplained, 1e-20 * total, 1e-300) / n)
    return float(misfit + 2 * k + 2 * k * (k + 1) / (n - k - 1))


def solve_nonlinear(evaluate, jacobian, x, y, weights, starts):
    """从几个起点出发逐步逼近，返回误差平方和最小的结果。"""
    root = np.sqrt(weights)
    best = None
    for start in starts:
        try:
            with np.errstate(all="ignore"):
                result = least_squares(
                    lambda p: (evaluate(x, p) - y) * root,
                    start,
                    jac=lambda p: jacobian(x, p) * root[:, None],
                    method="lm", x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12,
                    max_nfev=500,
                )
        except (ValueError, np.linalg.LinAlgError):  # 这个起点算出了无穷大
            continue
        if result.status > 0 and (best is None or result.cost < best.cost):
            best = result
    if best is None:
        raise ValueError("拟合没有收敛，这些数据可能不适合这种曲线")
    return best.x


def fit_linear(x, y, weighting=EQUAL):
    """拟合 y = a*x1 + b*x2 + ... + 截距。x 每行一个数据点、每列一个自变量。

    不确定度假设误差只在 y 上，各点误差互相独立，并且大致服从正态分布。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = x.shape
    if y.shape != (n,):
        raise ValueError("自变量和因变量的数据个数必须相同")
    if n < k + 1:
        raise ValueError(f"至少需要 {k + 1} 个有效的数据点")
    singular = {
        1: "所有 x 都相同，无法拟合直线",
        2: "数据点的 x、y 都在同一条直线上，无法确定平面",
    }.get(k, "这些数据无法确定全部参数：有的自变量不变，或者可以由其他自变量算出来。请去掉一些项，或降低次数")

    # 先平移、缩放各列，避免单位差别太大影响计算精度
    center = x.mean(axis=0)
    scale = np.abs(x - center).max(axis=0)
    if np.any(scale == 0):
        raise ValueError(singular)

    def design(values):
        return np.column_stack([(np.asarray(values) - center) / scale, np.ones(len(values))])

    matrix = design(x)

    def solve(weights, _start):
        root = np.sqrt(weights)
        return np.linalg.lstsq(matrix * root[:, None], y * root)[0]

    change = np.diag([*(1 / scale), 1.0])
    change[-1, :-1] = -center / scale
    return fit_general(
        solve,
        lambda values, inner: design(values) @ inner,
        lambda values, inner: design(values),
        lambda inner: (change @ inner, change),
        x, y, weighting, singular,
    )

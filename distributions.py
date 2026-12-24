"""用最大似然法（maximum likelihood）拟合常见的概率分布。"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import optimize, special, stats

CONFIDENCE = 0.95
LOW, HIGH = (1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2


@dataclass(frozen=True)
class Distribution:
    title: str
    names: str  # 各参数的符号
    meaning: str
    discrete: bool
    estimate: Callable  # estimate(x) -> 参数；没有合适的参数时抛出 ValueError
    freeze: Callable  # freeze(参数) -> scipy 的分布
    needs: Callable | None = None  # 数据不符合要求时返回原因
    interval: Callable | None = None  # interval(x, 参数) -> 每个参数的精确置信区间
    regular: bool = True  # 似然函数光滑，才能用曲率算标准误差


@dataclass(frozen=True)
class DistributionFit:
    model: Distribution
    params: np.ndarray
    errors: np.ndarray
    intervals: np.ndarray  # 每行是一个参数的 95% 置信区间
    log_likelihood: float
    aicc: float

    @property
    def frozen(self):
        return self.model.freeze(self.params)


def _normal_interval(x, params):
    n = len(x)
    mean, squares = np.mean(x), np.sum((x - np.mean(x)) ** 2)
    half = stats.t.ppf(HIGH, n - 1) * np.sqrt(squares / (n - 1) / n)
    return [(mean - half, mean + half),
            tuple(np.sqrt(squares / stats.chi2.ppf([HIGH, LOW], n - 1)))]


def _exponential_interval(x, params):
    return [tuple(stats.chi2.ppf([LOW, HIGH], 2 * len(x)) / (2 * np.sum(x)))]


def _uniform_interval(x, params):
    # 真正的端点只可能在数据外面，所以区间是单侧的
    low, high = params
    reach = (high - low) * ((1 - CONFIDENCE) ** (-1 / (len(x) - 1)) - 1)
    return [(low - reach, low), (high, high + reach)]


def _poisson_interval(x, params):
    total, n = np.sum(x), len(x)
    return [(stats.chi2.ppf(LOW, 2 * total) / (2 * n) if total else 0,
             stats.chi2.ppf(HIGH, 2 * total + 2) / (2 * n))]


def _share_interval(successes, failures):
    """成功概率的 Clopper-Pearson 区间。"""
    return (stats.beta.ppf(LOW, successes, failures + 1) if successes else 0,
            stats.beta.ppf(HIGH, successes + 1, failures) if failures else 1)


def _geometric_interval(x, params):
    n, failures = len(x), np.sum(x) - len(x)
    return [(stats.beta.ppf(LOW, n, failures + 1),
             stats.beta.ppf(HIGH, n, failures) if failures else 1)]


def _gamma(x):
    gap = np.log(np.mean(x)) - np.mean(np.log(x))
    shape = np.exp(optimize.brentq(
        lambda k: k - special.digamma(np.exp(k)) - gap, -15, 25))
    return shape, np.mean(x) / shape


def _weibull(x):
    logs = np.log(x)
    centered = logs - logs.max()  # 防止 x 的高次方溢出

    def score(k):
        weights = np.exp(k * centered)
        return np.sum(weights * logs) / np.sum(weights) - 1 / k - np.mean(logs)

    guess = 1.28 / np.std(logs)
    shape = optimize.brentq(score, guess / 100, guess * 100)
    return shape, np.exp(logs.max() + np.log(np.mean(np.exp(shape * centered))) / shape)


def _beta(x):
    mean, var = np.mean(x), np.var(x)
    size = max(mean * (1 - mean) / var - 1, 0.1)
    logs = np.array([np.mean(np.log(x)), np.mean(np.log1p(-x))])

    def score(p):
        a, b = np.exp(p)
        return special.digamma([a, b]) - special.digamma(a + b) - logs

    result = optimize.root(score, np.log([mean * size, (1 - mean) * size]), tol=1e-10)
    if not result.success:
        raise ValueError("没有收敛")
    return tuple(np.exp(result.x))


def _student(x):
    center, scale = np.median(x), stats.median_abs_deviation(x, scale="normal") or np.std(x)
    z = (x - center) / scale

    def loss(p):
        return -np.sum(stats.t.logpdf(z, np.exp(p[2]), p[0], np.exp(p[1])))

    best = min((optimize.minimize(loss, [0, 0, np.log(df)], method="L-BFGS-B",
                                  bounds=[(None, None), (-10, 10), (np.log(0.3), np.log(200))])
                for df in (2, 10)), key=lambda result: result.fun)
    if best.x[2] > np.log(199):
        raise ValueError("数据的尾部不比正态分布厚，用正态分布就够了")
    return center + scale * best.x[0], scale * np.exp(best.x[1]), np.exp(best.x[2])


def _negative_binomial(x):
    mean = np.mean(x)
    if np.var(x) <= mean:
        raise ValueError("数据不比泊松分布更分散，用泊松分布就够了")
    result = optimize.minimize_scalar(
        lambda r: -np.sum(stats.nbinom.logpmf(x, np.exp(r), np.exp(r) / (np.exp(r) + mean))),
        bounds=(-8, 12), method="bounded", options={"xatol": 1e-10})
    size = np.exp(result.x)
    return size, size / (size + mean)


def _positive(x):
    return None if np.all(x > 0) else "要求所有数据都大于 0"


def _counts(x):
    return None if np.all((x >= 0) & (x == np.round(x))) else "要求数据是 0、1、2…… 这样的整数"


def _whole(x):
    return None if np.all(x == np.round(x)) else "要求数据是整数"


DISTRIBUTIONS = {
    "normal": Distribution(
        "正态分布", "μσ", "μ 是平均值，σ 是标准差", False,
        lambda x: (np.mean(x), np.std(x)), lambda p: stats.norm(p[0], p[1]),
        interval=_normal_interval),
    "lognormal": Distribution(
        "对数正态分布", "μσ", "μ 和 σ 是 ln(x) 的平均值和标准差", False,
        lambda x: (np.mean(np.log(x)), np.std(np.log(x))),
        lambda p: stats.lognorm(p[1], scale=np.exp(p[0])), _positive,
        lambda x, p: _normal_interval(np.log(x), p)),
    "exponential": Distribution(
        "指数分布", "λ", "λ 是衰减的快慢，平均值是 1/λ", False,
        lambda x: (1 / np.mean(x),), lambda p: stats.expon(scale=1 / p[0]),
        lambda x: None if np.all(x >= 0) else "要求数据不能是负数", _exponential_interval),
    "gamma": Distribution(
        "伽马分布", "kθ", "k 决定形状，θ 决定宽窄，平均值是 kθ", False,
        _gamma, lambda p: stats.gamma(p[0], scale=p[1]), _positive),
    "weibull": Distribution(
        "韦布尔分布", "kλ", "k 决定形状，λ 决定宽窄", False,
        _weibull, lambda p: stats.weibull_min(p[0], scale=p[1]), _positive),
    "uniform": Distribution(
        "均匀分布", "ab", "a 和 b 是最小值和最大值", False,
        lambda x: (np.min(x), np.max(x)), lambda p: stats.uniform(p[0], p[1] - p[0]),
        interval=_uniform_interval, regular=False),
    "t": Distribution(
        "t 分布", "μsν", "μ 是中心，s 决定宽窄，自由度 ν 越小尾部越厚", False,
        _student, lambda p: stats.t(p[2], p[0], p[1])),
    "beta": Distribution(
        "贝塔分布", "αβ", "α 和 β 决定形状，平均值是 α/(α+β)", False,
        _beta, lambda p: stats.beta(p[0], p[1]),
        lambda x: None if np.all((x > 0) & (x < 1)) else "要求数据都在 0 和 1 之间"),
    "poisson": Distribution(
        "泊松分布", "λ", "λ 是平均次数", True,
        lambda x: (np.mean(x),), lambda p: stats.poisson(p[0]), _counts, _poisson_interval),
    "geometric": Distribution(
        "几何分布", "p", "p 是每次成功的概率，x 是第一次成功时试了几次", True,
        lambda x: (1 / np.mean(x),), lambda p: stats.geom(p[0]),
        lambda x: None if np.all((x >= 1) & (x == np.round(x))) else "要求数据是 1、2、3…… 这样的整数",
        _geometric_interval),
    "nbinom": Distribution(
        "负二项分布", "rp", "比泊松分布更分散，平均值是 r(1-p)/p", True,
        _negative_binomial, lambda p: stats.nbinom(p[0], p[1]), _counts),
    "randint": Distribution(
        "离散均匀分布", "ab", "从 a 到 b 的每个整数可能性相同，比如掷骰子", True,
        lambda x: (np.min(x), np.max(x)), lambda p: stats.randint(int(p[0]), int(p[1]) + 1),
        _whole, regular=False),
}
NAMES = (*DISTRIBUTIONS, "binomial")


def binomial(trials):
    """试验次数 n 要事先知道，只估计成功的概率 p。"""
    def needs(x):
        ok = np.all((x >= 0) & (x <= trials) & (x == np.round(x)))
        return None if ok else f"要求数据是 0 到 {trials} 之间的整数"

    return Distribution(
        f"二项分布（n = {trials}）" if trials > 1 else "伯努利分布（二项分布，n = 1）", "p",
        "p 是每次成功的概率", True,
        lambda x: (np.mean(x) / trials,), lambda p: stats.binom(trials, p[0]), needs,
        lambda x, p: [_share_interval(np.sum(x), trials * len(x) - np.sum(x))])


def log_likelihood(model, x, params):
    frozen = model.freeze(params)
    return float(np.sum(frozen.logpmf(x) if model.discrete else frozen.logpdf(x)))


def fit_distribution(x, model):
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0:
        raise ValueError("至少需要 3 个数据，而且不能全部相同")
    reason = model.needs(x) if model.needs else None
    if reason:
        raise ValueError(f"{model.title}{reason}")
    params = np.array(model.estimate(x), dtype=float)
    likelihood = log_likelihood(model, x, params)
    if not np.isfinite(likelihood):
        raise ValueError(f"{model.title}和这些数据不相符")
    k, n = len(params), len(x)
    errors = _errors(model, x, params) if model.regular else np.full(k, np.nan)
    if model.interval:
        intervals = np.array(model.interval(x, params), dtype=float)
    else:
        intervals = _wald(model, params, errors)
    aicc = -2 * likelihood + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf)
    return DistributionFit(model, params, errors, intervals, likelihood, aicc)


def _errors(model, x, params):
    """标准误差来自似然函数在最高点的弯曲程度：越弯，参数越确定。"""
    k = len(params)
    steps = np.array([1e-3 * (np.std(x) if name == "μ" and model.title != "对数正态分布"
                              else params[-1] if name == "μ" else value)
                      for name, value in zip(model.names, params)])
    if model.names[-1] == "p":  # 概率不能超过 1
        steps[-1] = min(steps[-1], (1 - params[-1]) / 10)
    moves = np.diag(steps)
    information = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            corners = [log_likelihood(model, x, params + a * moves[i] + b * moves[j])
                       for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
            information[i, j] = information[j, i] = -(
                corners[0] - corners[1] - corners[2] + corners[3]) / (4 * steps[i] * steps[j])
    try:
        variance = np.diag(np.linalg.inv(information))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)
    return np.sqrt(np.where(variance > 0, variance, np.nan))


def _wald(model, params, errors):
    """近似的置信区间。只能取正数的参数在对数尺度上计算，概率用 logit，区间不会越界。"""
    z = stats.norm.ppf(HIGH)
    rows = []
    for name, value, error in zip(model.names, params, errors):
        if name == "μ":
            rows.append((value - z * error, value + z * error))
        elif name == "p":
            middle, half = special.logit(value), z * error / (value * (1 - value))
            rows.append((special.expit(middle - half), special.expit(middle + half)))
        else:
            rows.append((value * np.exp(-z * error / value), value * np.exp(z * error / value)))
    return np.array(rows)


def candidates(x, trials=None):
    """这份数据可以试哪些分布。整数次数用离散分布，其他用连续分布。"""
    whole = _whole(x) is None
    if trials is None and whole and set(np.unique(x)) <= {0, 1}:
        trials = 1
    if trials == 1:
        return [binomial(1)]
    models = [model for model in DISTRIBUTIONS.values() if model.discrete == whole]
    if whole and len(np.unique(x)) > 15:
        # 取值很多的整数（比如考试分数）也常用正态分布。整数的间隔是 1，
        # 密度约等于概率，所以可以和离散分布放在一起比较
        models.append(DISTRIBUTIONS["normal"])
    return models + ([binomial(trials)] if trials else [])


def compare(x, trials=None):
    """返回 (按 AICc 从小到大排好的拟合结果, [(不能用的分布, 原因)])。"""
    fits, skipped = [], []
    for model in candidates(x, trials):
        try:
            fits.append(fit_distribution(x, model))
        except ValueError as error:
            skipped.append((model.title, str(error).removeprefix(model.title)))
    if not fits:
        raise ValueError("没有找到合适的分布：" + "；".join(f"{a}{b}" for a, b in skipped))
    return sorted(fits, key=lambda fit: fit.aicc), skipped


def recommend(fits):
    """AICc 相差不到 2 的分布分不出好坏，选参数最少的；一样多时选更常用的。"""
    usual = [model.title for model in DISTRIBUTIONS.values()]

    def order(fit):
        title = fit.model.title
        return len(fit.params), usual.index(title) if title in usual else -1

    return min((fit for fit in fits if fit.aicc - fits[0].aicc < 2), key=order)


def ks_distance(x, frozen):
    """数据的累积比例和分布函数之间的最大距离。"""
    order = np.sort(x)
    n = len(order)
    below = frozen.cdf(order)
    return max(np.max(np.arange(1, n + 1) / n - below), np.max(below - np.arange(n) / n))


def ks_test(x, fit, repeats=500):
    """KS 检验，返回 (距离, p 值)。

    参数是从同一份数据估计的，教科书上的 KS 表会让 p 值偏大。所以从拟合出的分布里
    反复抽样、重新拟合，看实际的距离在其中排在哪里。
    """
    distance = ks_distance(x, fit.frozen)
    rng = np.random.default_rng(0)
    digits = next((d for d in range(9) if np.array_equal(np.round(x, d), x)), None)
    larger = used = 0
    for sample in fit.frozen.rvs((repeats, len(x)), random_state=rng):
        if digits is not None:  # 数据只记录到几位小数，抽样也同样取整
            sample = np.round(sample, digits)
            if fit.model.needs is _positive:
                sample = np.maximum(sample, 10.0**-digits)
        try:
            refit = fit.model.freeze(fit.model.estimate(sample))
        except ValueError:
            continue
        used += 1
        larger += ks_distance(sample, refit) >= distance
    return distance, (larger + 1) / (used + 1)


def chi_square_test(x, fit):
    """卡方检验，返回 (统计量, 自由度, p 值, 分组表)。期望次数不到 5 的相邻取值合并成一组。"""
    frozen, n = fit.frozen, len(x)
    top = int(max(x.max(), frozen.ppf(1 - 1e-6)))
    bottom = int(min(x.min(), frozen.support()[0]))
    values = np.arange(bottom, top + 1)
    expected = n * frozen.pmf(values)
    expected[-1] += n * frozen.sf(top)
    observed = np.array([np.sum(x == value) for value in values], dtype=float)
    groups = []  # [起点, 终点, 实际次数, 期望次数]
    start, seen, wanted = 0, 0.0, 0.0
    for i in range(len(values)):
        seen, wanted = seen + observed[i], wanted + expected[i]
        if wanted >= 5:
            groups.append([values[start], values[i], seen, wanted])
            start, seen, wanted = i + 1, 0.0, 0.0
    if start < len(values):
        if not groups:
            return float("nan"), 0, float("nan"), []
        groups[-1][1] = values[-1]
        groups[-1][2] += seen
        groups[-1][3] += wanted
    statistic = sum((o - e) ** 2 / e for _, _, o, e in groups)
    # 估计参数会用掉自由度；均匀分布的端点直接取自最小值和最大值，不影响自由度
    dof = len(groups) - 1 - (len(fit.params) if fit.model.regular else 0)
    return statistic, dof, float(stats.chi2.sf(statistic, dof)) if dof > 0 else float("nan"), groups

"""用残差检查拟合结果可不可信。残差 = 实际值 - 拟合值。"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from equations import p_text

FEWEST_POINTS = 8


@dataclass(frozen=True)
class Check:
    title: str
    ok: bool | None  # None 表示数据太少，没法判断
    text: str


def runs_test(residuals):
    """游程检验：残差的正负号如果总是连成一片，说明还有规律没拟合出来。返回单侧 p 值。"""
    signs = residuals[residuals != 0] > 0
    positive, negative = signs.sum(), (~signs).sum()
    n = positive + negative
    if positive == 0 or negative == 0:
        return float("nan")
    runs = 1 + np.sum(signs[1:] != signs[:-1])
    mean = 2 * positive * negative / n + 1
    variance = (mean - 1) * (mean - 2) / (n - 1)
    if variance <= 0:
        return float("nan")
    return float(stats.norm.cdf((runs + 0.5 - mean) / np.sqrt(variance)))


def check_residuals(fit, order, fitted):
    """order 用来给数据点排序：二维拟合用 x，其他用拟合值。"""
    standard = fit.standard_residuals
    usable = np.isfinite(standard)
    # 残差小到只剩计算误差时，检验没有意义
    exact = np.max(np.abs(fit.residuals)) <= 1e-9 * max(np.max(np.abs(fitted)), 1e-300)
    if exact:
        return [Check("残差检查", True, "拟合值和数据完全吻合")]
    if fit.dof < 3 or usable.sum() < FEWEST_POINTS:
        return [Check("残差检查", None, f"数据点太少，至少要 {FEWEST_POINTS} 个点才能检查")]

    checks = []
    p = runs_test(fit.residuals[np.argsort(order, kind="stable")])
    if np.isfinite(p):
        ok = bool(p >= 0.05)
        text = "没有明显规律，模型的形状合适" if ok else "正负连成一片，可能模型不合适，或者相邻的点互相影响"
        checks.append(Check("残差有没有规律", ok, f"{text}（游程检验 {p_text(p)}）"))

    if np.ptp(fitted) > 0:
        p = stats.spearmanr(np.abs(standard[usable]), fitted[usable]).pvalue
        ok = bool(p >= 0.05)
        text = "各处的误差大小差不多" if ok else "误差随拟合值变大或变小，可以考虑加权拟合"
        checks.append(Check("误差大小是否一致", ok, f"{text}（等级相关检验 {p_text(p)}）"))

    if usable.sum() <= 5000:
        p = stats.shapiro(standard[usable]).pvalue
        ok = bool(p >= 0.05)
        text = "看不出偏离正态分布" if ok else "不太像正态分布，置信区间可能不准"
        checks.append(Check("误差是否服从正态分布", ok, f"{text}（Shapiro-Wilk 检验 {p_text(p)}）"))

    far = int(np.sum(np.abs(standard[usable]) > 3))
    text = f"有 {far} 个点离拟合结果特别远（标准化残差超过 3）" if far else "没有特别离谱的点"
    checks.append(Check("离谱的点", far == 0, text))
    return checks


def normal_quantiles(values):
    """每个值按大小排名后，在标准正态分布里对应的位置，用来画 Q-Q 图。"""
    ranks = stats.rankdata(values, method="ordinal")
    return stats.norm.ppf((ranks - 0.375) / (len(values) + 0.25))

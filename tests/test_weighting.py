import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_line
from fitting import ROBUST, Weighting, fit_linear

RNG = np.random.default_rng(0)
X = np.arange(30.0)


def coverage(make_fit, runs=600):
    """重复模拟，看 95% 置信区间有多少次包含真实斜率 2。"""
    hits = 0
    for _ in range(runs):
        fit = make_fit()
        hits += abs(fit.params[0] - 2) < fit.quantile * fit.errors[0]
    return hits / runs


def test_measurement_errors_match_formula():
    sigma = 0.5 + 0.1 * X
    y = 2 * X + 1 + RNG.normal(0, sigma)
    fit = fit_linear(X[:, None], y, Weighting.from_errors(sigma))
    design = np.column_stack([X, np.ones(30)])
    cov = np.linalg.inv((design.T / sigma**2) @ design)
    assert fit.params == pytest.approx(cov @ (design.T / sigma**2) @ y)
    assert fit.errors == pytest.approx(np.sqrt(np.diag(cov)))
    # 测量误差已知时，标准化残差的大小应该接近 1
    assert 0.4 < fit.chi2_reduced < 1.8


def test_half_life_gives_more_weight_to_recent_points():
    weighting = Weighting.from_half_life(X, 5)
    assert weighting.weights[-1] == 1
    assert weighting.weights[-6] == pytest.approx(0.5)
    y = np.where(X < 15, 0, 3 * (X - 15))  # 后半段斜率是 3
    slope = fit_linear(X[:, None], y, weighting).params[0]
    assert fit_linear(X[:, None], y).params[0] < slope < 3


def test_half_life_intervals_are_honest():
    weighting = Weighting.from_half_life(X, 8)
    share = coverage(lambda: fit_linear(X[:, None], 2 * X + RNG.normal(size=30), weighting))
    assert 0.92 < share < 0.985


def test_robust_fit_resists_outliers():
    y = 2 * X + 1 + RNG.normal(0, 0.5, 30)
    y[[3, 27]] += [60, -80]
    fit = fit_linear(X[:, None], y, ROBUST)
    assert fit.params == pytest.approx([2, 1], abs=0.5)
    assert abs(fit_linear(X[:, None], y).params[0] - 2) > 0.5
    assert fit.weights[[3, 27]].max() < 0.05 and np.median(fit.weights) == 1


def test_robust_intervals_are_honest():
    def make_fit():
        return fit_linear(X[:, None], 2 * X + RNG.standard_t(3, 30), ROBUST)
    assert 0.92 < coverage(make_fit) < 0.98


@pytest.mark.parametrize("make", [
    lambda: Weighting.from_errors([1, 0, 1]),
    lambda: Weighting.from_half_life(X, 0),
    lambda: fit_linear(X[:, None], 2 * X, Weighting.from_half_life(X, 0.1)),
])
def test_rejects_bad_weights(make):
    with pytest.raises(ValueError):
        make()


def test_command_with_error_column(tmp_path, capsys):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": X, "y": 2 * X + RNG.normal(size=30), "误差": 1.0}).to_excel(path, index=False)
    fit_line.main([str(path), "--yerr", "误差"])
    assert "χ²/自由度" in capsys.readouterr().out
    assert "error_y" in (tmp_path / "data_fit.html").read_text(encoding="utf-8")

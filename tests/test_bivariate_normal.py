import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_bivariate_normal as command
from fit_bivariate_normal import fit_bivariate_normal, mardia_test
from fitting import fit_linear

EXAMPLE = Path(__file__).parents[1] / "examples" / "distributions.xlsx"
POINTS = np.random.default_rng(0).multivariate_normal([170, 65], [[64, 50], [50, 81]], 300)


def test_matches_scipy():
    fit = fit_bivariate_normal(POINTS)
    mean, cov = stats.multivariate_normal.fit(POINTS)
    assert fit.mean == pytest.approx(mean)
    assert fit.cov == pytest.approx(cov)
    pearson = stats.pearsonr(*POINTS.T)
    assert fit.rho == pytest.approx(pearson.statistic)
    assert fit.p_value == pytest.approx(pearson.pvalue, rel=1e-6, abs=1e-300)
    interval = pearson.confidence_interval()
    assert fit.intervals[4] == pytest.approx([interval.low, interval.high])


def test_slope_is_the_least_squares_slope():
    fit = fit_bivariate_normal(POINTS)
    slope = fit.rho * fit.sigma[1] / fit.sigma[0]
    assert slope == pytest.approx(fit_linear(POINTS[:, :1], POINTS[:, 1]).slopes[0])


def test_ellipse_contains_the_stated_share():
    fit = fit_bivariate_normal(POINTS)
    assert fit.distance2(fit.ellipse(0.95)) == pytest.approx(stats.chi2.ppf(0.95, 2))
    inside = np.mean(fit.distance2(POINTS) < stats.chi2.ppf(0.95, 2))
    assert inside == pytest.approx(0.95, abs=0.04)


def test_mardia():
    assert min(mardia_test(POINTS, fit_bivariate_normal(POINTS))) > 0.025
    skewed = np.random.default_rng(0).exponential(size=(300, 2))
    assert min(mardia_test(skewed, fit_bivariate_normal(skewed))) < 0.001


@pytest.mark.parametrize("points", [
    [[1, 2], [2, 3], [3, 5]],
    [[1, 1], [1, 2], [1, 3], [1, 4]],
    [[1, 2], [2, 4], [3, 6], [4, 8]],
])
def test_rejects_unusable_data(points):
    with pytest.raises(ValueError):
        fit_bivariate_normal(points)


def test_command_line(tmp_path, capsys):
    output = tmp_path / "out.png"
    command.main([str(EXAMPLE), "--sheet", "身高体重", "--output", str(output)])
    assert "相关系数 ρ" in capsys.readouterr().out
    assert "三维密度图" in output.with_suffix(".html").read_text(encoding="utf-8")

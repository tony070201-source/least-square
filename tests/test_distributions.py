import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_distribution as command
from distributions import (DISTRIBUTIONS, binomial, chi_square_test, compare, fit_distribution,
                           ks_test, recommend)

RNG = np.random.default_rng(3)
SAMPLES = {
    "normal": (RNG.normal(50, 8, 200), (50, 8)),
    "lognormal": (RNG.lognormal(1, 0.7, 200), (1, 0.7)),
    "exponential": (RNG.exponential(3, 200), (1 / 3,)),
    "gamma": (RNG.gamma(3, 2, 200), (3, 2)),
    "weibull": (4 * RNG.weibull(2.5, 200), (2.5, 4)),
    "uniform": (RNG.uniform(2, 9, 200), (2, 9)),
    "t": (5 + 2 * RNG.standard_t(3, 200), (5, 2, 3)),
    "beta": (RNG.beta(2, 5, 200), (2, 5)),
    "poisson": (RNG.poisson(4, 200), (4,)),
    "geometric": (RNG.geometric(0.3, 200), (0.3,)),
    "nbinom": (RNG.negative_binomial(3, 0.4, 200), (3, 0.4)),
}


@pytest.mark.parametrize("name", SAMPLES)
def test_recovers_parameters(name):
    x, truth = SAMPLES[name]
    fit = fit_distribution(x, DISTRIBUTIONS[name])
    width = fit.intervals[:, 1] - fit.intervals[:, 0]
    assert np.all(np.abs(fit.params - truth) < 2 * width)
    assert np.all(fit.intervals[:, 0] <= fit.params) and np.all(fit.params <= fit.intervals[:, 1])


@pytest.mark.parametrize("name, dist, fixed", [
    ("lognormal", stats.lognorm, {"floc": 0}),
    ("gamma", stats.gamma, {"floc": 0}),
    ("weibull", stats.weibull_min, {"floc": 0}),
    ("beta", stats.beta, {"floc": 0, "fscale": 1}),
    ("t", stats.t, {}),
])
def test_at_least_as_likely_as_scipy(name, dist, fixed):
    x, _ = SAMPLES[name]
    fit = fit_distribution(x, DISTRIBUTIONS[name])
    assert fit.log_likelihood >= np.sum(dist.logpdf(x, *dist.fit(x, **fixed))) - 1e-6


def test_standard_errors_match_textbook_formulas():
    n = 200
    normal = fit_distribution(SAMPLES["normal"][0], DISTRIBUTIONS["normal"])
    sigma = normal.params[1]
    assert normal.errors == pytest.approx([sigma / np.sqrt(n), sigma / np.sqrt(2 * n)], rel=1e-4)
    rate = fit_distribution(SAMPLES["exponential"][0], DISTRIBUTIONS["exponential"])
    assert rate.errors[0] == pytest.approx(rate.params[0] / np.sqrt(n), rel=1e-4)
    count = fit_distribution(SAMPLES["poisson"][0], DISTRIBUTIONS["poisson"])
    assert count.errors[0] == pytest.approx(np.sqrt(count.params[0] / n), rel=1e-4)


def test_intervals_match_scipy():
    x, _ = SAMPLES["normal"]
    fit = fit_distribution(x, DISTRIBUTIONS["normal"])
    expected = stats.t.interval(0.95, len(x) - 1, np.mean(x), stats.sem(x))
    assert fit.intervals[0] == pytest.approx(expected)
    hits = np.array([1] * 7 + [0] * 13)
    share = fit_distribution(hits, binomial(1))
    exact = stats.binomtest(7, 20).proportion_ci(method="exact")
    assert share.intervals[0] == pytest.approx([exact.low, exact.high])


@pytest.mark.parametrize("name", ["exponential", "lognormal", "poisson", "geometric", "nbinom"])
def test_recommends_the_right_distribution(name):
    fits, _ = compare(np.asarray(SAMPLES[name][0], dtype=float))
    assert recommend(fits).model is DISTRIBUTIONS[name]


def test_binomial_and_dice():
    rng = np.random.default_rng(0)
    fits, _ = compare(rng.binomial(10, 0.6, 200).astype(float), trials=10)
    assert recommend(fits).model.title == "二项分布（n = 10）"
    assert fits[0].params[0] == pytest.approx(0.6, abs=0.05)
    dice, _ = compare(rng.integers(1, 7, 200).astype(float))
    assert recommend(dice).model is DISTRIBUTIONS["randint"]
    coin, _ = compare(rng.integers(0, 2, 50).astype(float))
    assert [fit.model.title for fit in coin] == ["伯努利分布（二项分布，n = 1）"]


def test_integer_scores_also_try_normal():
    scores = np.random.default_rng(0).normal(70, 10, 200).round()
    assert recommend(compare(scores)[0]).model is DISTRIBUTIONS["normal"]


def test_goodness_of_fit():
    x, _ = SAMPLES["normal"]
    assert ks_test(x, fit_distribution(x, DISTRIBUTIONS["normal"]), 99)[1] > 0.05
    skewed, _ = SAMPLES["exponential"]
    assert ks_test(skewed, fit_distribution(skewed, DISTRIBUTIONS["normal"]), 99)[1] < 0.05


def test_chi_square_matches_scipy():
    dice = np.repeat([1, 2, 3, 4, 5, 6], [15, 22, 18, 25, 20, 20])
    statistic, dof, p, groups = chi_square_test(
        dice, fit_distribution(dice, DISTRIBUTIONS["randint"]))
    expected = stats.chisquare([15, 22, 18, 25, 20, 20])
    assert (statistic, dof) == (pytest.approx(expected.statistic), 5)
    assert p == pytest.approx(expected.pvalue)
    counts = SAMPLES["poisson"][0]
    groups = chi_square_test(counts, fit_distribution(counts, DISTRIBUTIONS["poisson"]))[3]
    assert sum(group[2] for group in groups) == len(counts)
    assert sum(group[3] for group in groups) == pytest.approx(len(counts))
    assert all(group[3] >= 5 for group in groups)


@pytest.mark.parametrize("x, name", [
    ([1, 1, 1, 1], "normal"),
    ([1, 2], "normal"),
    ([-1, 1, 2], "gamma"),
    ([0.5, 1, 2], "poisson"),
    ([0.5, 1, 2], "beta"),
    ([4, 5, 5, 6], "nbinom"),
])
def test_rejects_unusable_data(x, name):
    with pytest.raises(ValueError):
        fit_distribution(x, DISTRIBUTIONS[name])


def test_command_line(tmp_path, capsys):
    path = tmp_path / "数据.xlsx"
    pd.DataFrame({"命中": np.random.default_rng(0).binomial(10, 0.6, 100)}).to_excel(path, index=False)
    command.main([str(path), "--dist", "binomial", "--trials", "10", "--between", "10", "10"])
    out = capsys.readouterr().out
    assert "二项分布（n = 10）" in out and "在 10 到 10 之间的概率 = 0.00" in out
    command.main([str(path)])
    assert "推荐：" in capsys.readouterr().out
    assert "分布排名" in (tmp_path / "数据_fit.html").read_text(encoding="utf-8")
    for bad in (["--dist", "binomial"], ["--trials", "5"], ["--dist", "beta"], ["--between", "5", "1"]):
        if bad == ["--trials", "5"]:
            command.main([str(path), *bad])  # 二项分布不能用，其他分布照常比较
            assert "推荐：  二项" not in capsys.readouterr().out
        else:
            with pytest.raises(SystemExit):
                command.main([str(path), *bad])

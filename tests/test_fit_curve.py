import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_curve as command
from curves import MODELS, derived_values, fit_curve, format_curve
from fitting import EQUAL, Weighting, fit_linear

X = np.linspace(0.5, 10, 40)
NOISE = np.random.default_rng(0).normal(0, 0.3, 40)


@pytest.mark.parametrize("model, function, start", [
    ("poly", lambda x, a, b, c: a * x**2 + b * x + c, (0.5, -3, 4)),
    ("exp", lambda x, a, b: a * np.exp(b * x), (2, 0.3)),
    ("exp", lambda x, a, b: a * np.exp(b * x), (-5, -0.8)),
    ("power", lambda x, a, b: a * x**b, (3, 1.7)),
    ("log", lambda x, a, b: a * np.log(x) + b, (4, -2)),
    ("expc", lambda x, a, b, c: a * np.exp(b * x) + c, (20, -0.5, 6)),
    ("sin", lambda x, a, b, c, d: a * np.sin(b * x + c) + d, (3, 1.9, -0.7, 10)),
    ("gauss", lambda x, a, b, c, d: a * np.exp(-(x - b) ** 2 / (2 * c**2)) + d, (-8, 6, 1.1, 3)),
    ("logistic", lambda x, a, b, c: a / (1 + np.exp(-b * (x - c))), (40, -1.3, 5)),
])
@pytest.mark.parametrize("sigma", [None, 0.1 + 0.05 * X])
def test_matches_scipy(model, function, start, sigma):
    y = function(X, *start) + NOISE
    fit = fit_curve(X, y, model, weighting=Weighting.from_errors(sigma) if sigma is not None else EQUAL)
    params, cov = curve_fit(function, X, y, p0=start, sigma=sigma, absolute_sigma=sigma is not None)
    assert fit.params == pytest.approx(params, rel=1e-4)
    assert fit.errors == pytest.approx(np.sqrt(np.diag(cov)), rel=1e-3)
    assert fit.predict(X) == pytest.approx(function(X, *params), rel=1e-4, abs=1e-4)


def test_first_degree_matches_line():
    y = 2 * X + 1 + NOISE
    curve = fit_curve(X, y, "poly", 1)
    line = fit_linear(X[:, None], y)
    assert curve.params == pytest.approx(line.params)
    assert curve.errors == pytest.approx(line.errors)
    assert curve.mean_error(X) == pytest.approx(line.mean_error(X[:, None]))


def test_polynomial_is_accurate_for_large_x():
    years = np.arange(2000, 2025)
    u = years - 2012
    y = 0.01 * u**3 - 0.2 * u**2 + u + 50
    fit = fit_curve(years, y, "poly", 3)
    assert fit.predict(years) == pytest.approx(y)
    assert fit.params[0] == pytest.approx(0.01)


@pytest.mark.parametrize("x, y, model, degree", [
    ([1, 2], [1, 2], "poly", 2),
    ([1, 1, 2], [1, 2, 3], "poly", 2),
    ([1, 2, 3], [1, 2, 3], "poly", 7),
    ([0, 1, 2], [1, 2, 3], "log", 2),
    ([-1, 1, 2], [1, 2, 3], "power", 2),
    ([1, 2, 3], [0, 0, 0], "exp", 2),
    ([1, 2], [1, 2, 3], "exp", 2),
])
def test_rejects_unusable_data(x, y, model, degree):
    with pytest.raises(ValueError):
        fit_curve(x, y, model, degree)


def test_no_uncertainty_without_spare_points():
    fit = fit_curve([0, 1, 2], [1, 2, 5], "poly", 2)
    assert fit.params == pytest.approx([1, 0, 1], abs=1e-9)
    assert np.isnan(fit.errors).all()


@pytest.mark.parametrize("model, y, message", [
    ("sin", 0.1 * X**2, "半个周期|收敛"),
    ("gauss", np.exp(0.1 * X), "峰|收敛|参数"),
    ("logistic", np.exp(0.5 * X), "转折点|收敛"),
    ("expc", 2 * X + 1 + NOISE / 100, "直线|收敛"),
])
def test_rejects_shapes_the_data_does_not_show(model, y, message):
    with pytest.raises(ValueError, match=message):
        fit_curve(X, y, model)


def test_derived_values():
    decay = fit_curve(X, 5 * np.exp(-0.2 * X), "exp")
    assert derived_values(decay, "exp")[0][1] == pytest.approx(np.log(2) / 0.2)
    wave = fit_curve(X, SHAPES["sin"](X), "sin")
    assert derived_values(wave, "sin")[0][1] == pytest.approx(2 * np.pi / 1.2)


def test_formats():
    assert format_curve([2, -1, -3], "expc") == "y = 2·e^(-1x) - 3"
    assert format_curve([2, 3, 1, 4], "gauss") == "y = 2·exp(-(x - 3)²/(2·1²)) + 4"
    assert format_curve([9, 2, -5], "logistic") == "y = 9/(1 + e^(-(2)·(x + 5)))"
    assert format_curve([2, -3, 1], "poly") == "y = 2x² - 3x + 1"
    assert format_curve([2, 0.3], "exp") == "y = 2·e^(0.3x)"
    assert format_curve([2, -0.5], "power") == "y = 2·x^(-0.5)"
    assert format_curve([2, -1], "log") == "y = 2·ln(x) - 1"


SHAPES = {
    "sin": lambda x: 3 * np.sin(1.2 * x + 0.5) + 8,
    "gauss": lambda x: 9 * np.exp(-(x - 4) ** 2 / 2) + 2,
    "logistic": lambda x: 20 / (1 + np.exp(-1.5 * (x - 5))),
}


@pytest.mark.parametrize("model", MODELS)
def test_command(tmp_path, capsys, model):
    path = tmp_path / "data.xlsx"
    y = SHAPES.get(model, lambda x: 2 * np.exp(0.3 * x))(X) + NOISE
    pd.DataFrame({"x": X, "y": y}).to_excel(path, index=False)
    command.main([str(path), "--model", model])
    assert "95% 置信区间" in capsys.readouterr().out
    assert (tmp_path / "data_fit.png").exists()
    assert (tmp_path / "data_fit_residuals.png").exists()

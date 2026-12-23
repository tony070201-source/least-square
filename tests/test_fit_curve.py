import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_curve as curves
from fit_curve import fit_curve, format_curve
from least_squares import fit_linear

X = np.linspace(0.5, 10, 40)
NOISE = np.random.default_rng(0).normal(0, 0.3, 40)


@pytest.mark.parametrize("model, function, start", [
    ("poly", lambda x, a, b, c: a * x**2 + b * x + c, (0.5, -3, 4)),
    ("exp", lambda x, a, b: a * np.exp(b * x), (2, 0.3)),
    ("exp", lambda x, a, b: a * np.exp(b * x), (-5, -0.8)),
    ("power", lambda x, a, b: a * x**b, (3, 1.7)),
    ("log", lambda x, a, b: a * np.log(x) + b, (4, -2)),
])
def test_matches_scipy(model, function, start):
    y = function(X, *start) + NOISE
    fit = fit_curve(X, y, model)
    params, cov = curve_fit(function, X, y, p0=start)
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


def test_formats():
    assert format_curve([2, -3, 1], "poly") == "y = 2x² - 3x + 1"
    assert format_curve([2, 0.3], "exp") == "y = 2·e^(0.3x)"
    assert format_curve([2, -0.5], "power") == "y = 2·x^(-0.5)"
    assert format_curve([2, -1], "log") == "y = 2·ln(x) - 1"


@pytest.mark.parametrize("model", curves.MODELS)
def test_command(tmp_path, capsys, model):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": X, "y": 2 * np.exp(0.3 * X) + NOISE}).to_excel(path, index=False)
    curves.main([str(path), "--model", model])
    assert "95% 置信区间" in capsys.readouterr().out
    assert (tmp_path / "data_fit.png").exists()

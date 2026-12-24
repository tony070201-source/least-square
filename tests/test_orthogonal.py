import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_line as command
from curves import fit_curve
from fitting import Weighting, fit_linear

# Pearson 的数据和 York 的权重，检验这类方法的经典例子
X = np.array([0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4])
Y = np.array([5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5])
SX = np.array([1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1]) ** -0.5
SY = np.array([1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500]) ** -0.5


def test_york():
    fit = fit_linear(X[:, None], Y, Weighting.from_errors(SY, SX))
    assert fit.params == pytest.approx([-0.48053341, 5.47991022], rel=1e-7)
    assert fit.chi2_reduced == pytest.approx(1.4832942, rel=1e-6)
    assert fit.orthogonal


def test_swapping_axes_gives_the_same_line():
    forward = fit_linear(X[:, None], Y, Weighting.from_errors(SY, SX))
    backward = fit_linear(Y[:, None], X, Weighting.from_errors(SX, SY))
    assert backward.params[0] == pytest.approx(1 / forward.params[0], rel=1e-6)


def test_small_x_errors_change_nothing():
    plain = fit_curve(X, Y, "poly", 2, Weighting.from_errors(SY))
    fit = fit_curve(X, Y, "poly", 2, Weighting.from_errors(SY, np.full(10, 1e-7)))
    assert fit.params == pytest.approx(plain.params, rel=1e-6)
    assert fit.errors == pytest.approx(plain.errors, rel=1e-6)


def test_corrects_the_slope():
    # 忽略 x 的误差会让斜率偏小
    rng = np.random.default_rng(0)
    true = np.linspace(0, 10, 400)
    x, y = true + rng.normal(0, 2, 400), 3 * true + rng.normal(0, 1, 400)
    fit = fit_linear(x[:, None], y, Weighting.from_errors(np.ones(400), np.full(400, 2.0)))
    assert fit_linear(x[:, None], y).params[0] < 2.6
    assert fit.params[0] == pytest.approx(3, abs=3 * fit.errors[0])


def test_command_line(tmp_path, capsys):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": X, "y": Y, "dx": SX, "dy": SY}).to_excel(path, index=False)
    command.main([str(path), "--xerr", "dx", "--yerr", "dy"])
    out = capsys.readouterr().out
    assert "y = -0.4805x + 5.48" in out and "正交距离回归" in out
    with pytest.raises(SystemExit, match="--yerr"):
        command.main([str(path), "--xerr", "dx"])

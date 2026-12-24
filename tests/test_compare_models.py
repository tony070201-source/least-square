import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import compare_models
from compare_models import compare, recommend
from diagnostics import check_residuals, runs_test
from fitting import fit_linear

RNG = np.random.default_rng(3)
X = np.linspace(0.5, 10, 40)
NOISE = RNG.normal(0, 0.3, 40)


@pytest.mark.parametrize("y, expected", [
    (5 + NOISE, "常数（x 没有影响）"),
    (2 * X + 1 + NOISE, "直线"),
    (X**2 - 6 * X + NOISE, "2 次多项式"),
    (3 * np.sin(1.7 * X) + 9 + NOISE, "正弦"),
    (15 * np.exp(-(X - 5) ** 2 / 1.5) + 2 + NOISE, "高斯峰"),
    (30 / (1 + np.exp(-1.5 * (X - 5))) + NOISE, "S 形（Logistic）"),
    (20 * np.exp(-0.6 * X) + 5 + NOISE, "带常数项的指数"),
])
def test_recommends_the_true_model(y, expected):
    candidates, _ = compare(X, y)
    chosen, reason = recommend(candidates)
    assert chosen.title == expected
    assert reason
    assert sum(item.share for item in candidates) == pytest.approx(1)


def test_exact_line_is_not_beaten_by_higher_degree():
    chosen, _ = recommend(compare(X, 2 * X + 1)[0])
    assert chosen.title == "直线"


def test_explains_models_that_cannot_be_used():
    _, rejected = compare(X - 5, 2 * X + NOISE)
    assert any("大于 0" in why for _, why in rejected)


def test_too_few_points():
    with pytest.raises(ValueError, match="太少"):
        compare(np.array([1.0, 2, 3]), np.array([1.0, 2, 4]))


def test_runs_test_finds_pattern():
    assert runs_test(np.repeat([1.0, -1, 1], 10)) < 0.001
    assert runs_test(RNG.normal(size=200)) > 0.01


def test_checks_warn_when_line_is_fitted_to_curve():
    y = X**2 + NOISE
    fit = fit_linear(X[:, None], y)
    checks = {check.title: check.ok for check in check_residuals(fit, X, y - fit.residuals)}
    assert checks["残差有没有规律"] is False


def test_checks_need_enough_points():
    fit = fit_linear([[0], [1], [2], [3]], [0, 1, 0, 1])
    assert check_residuals(fit, np.arange(4), np.zeros(4))[0].ok is None


def test_command(tmp_path, capsys):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": X, "y": 2 * X + NOISE}).to_excel(path, index=False)
    compare_models.main([str(path)])
    assert "推荐：  直线" in capsys.readouterr().out
    html = (tmp_path / "data_fit.html").read_text(encoding="utf-8")
    assert "模型排名" in html and "正态 Q-Q 图" in html

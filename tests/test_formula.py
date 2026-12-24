import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_curve as command
from curves import fit_curve
from fitting import Weighting
from formula import Formula, fit_formula, parse_start

X = np.linspace(0.5, 20, 50)


@pytest.mark.parametrize("text, params", [
    ("a*exp(-b*x) + c", (20, 0.4, 5)),
    ("a*x/(b+x)", (8, 3)),
    ("a*exp(-(x-b)^2/(2*c^2)) + d", (7, 9, 1.2, 1)),
    ("a*x^b*exp(-c*x)", (4, 2, 0.5)),
    ("a*(x-b)^2 + c", (2, 4, -9)),
    ("a*x^2 + b*x + c", (1, -3, 4)),
])
def test_finds_parameters_without_a_start(text, params):
    formula = Formula(text)
    y = formula.evaluate(X, params)
    y = y + np.random.default_rng(0).normal(0, 0.01 * np.ptp(y), len(X))
    fit = fit_formula(X, y, formula)
    assert np.all(np.abs(fit.params - params) < 5 * fit.errors)
    assert fit.r_squared > 0.99


def test_same_as_built_in_curve():
    rng = np.random.default_rng(1)
    y = 20 * np.exp(-0.4 * X) + 5 + rng.normal(0, 0.3, len(X))
    weighting = Weighting.from_errors(0.1 + 0.02 * X, np.full(len(X), 0.1))
    ours = fit_formula(X, y, Formula("a*exp(b*x)+c"), weighting)
    built_in = fit_curve(X, y, "expc", weighting=weighting)
    assert ours.params == pytest.approx(built_in.params, rel=1e-5)
    assert ours.errors == pytest.approx(built_in.errors, rel=1e-5)


def test_sine_does_not_wiggle_between_points():
    y = 3 * np.sin(1.7 * X + 0.5) + 9
    fit = fit_formula(X, y, Formula("a*sin(b*x+c)+d"))
    assert abs(fit.params[1]) == pytest.approx(1.7, rel=1e-4)


@pytest.mark.parametrize("text, message", [
    ("2x + a", "乘号"),
    ("", "看不懂"),
    ("a + b", "要有 x"),
    ("x + 1", "待定的参数"),
    ("sin*x + a", "括号"),
    ("a(x+1)", "不认识的函数"),
    ("__import__('os').system('ls')*x", "不认识的函数"),
    ("a.b*x", "不能用"),
    ("[a for a in x]", "不能用"),
    ("a*x if x else 1", "不能用"),
    ("a*'x'", "不能用"),
])
def test_rejects_other_text(text, message):
    with pytest.raises(ValueError, match=message):
        Formula(text)


@pytest.mark.parametrize("text, message", [
    ("a*b*x", "互相代替"),
    ("a*sqrt(x-5)", "起点"),
])
def test_rejects_unusable_formula(text, message):
    with pytest.raises(ValueError, match=message):
        fit_formula(X, 2 * X, Formula(text))


def test_format():
    formula = Formula("y＝a×x²−b*(x-c)^2")
    assert formula.names == ["a", "b", "c"]
    assert formula.format([-2, -3, -4]) == "y = -2 * x^2 + 3 * (x + 4)^2"
    assert Formula("x^a").format([-1.5]) == "y = x^(-1.5)" or \
        Formula("x^a").format([-1.5]) == "y = x^-1.5"


def test_start():
    assert parse_start("b=2, a=1", ["a", "b"]) == pytest.approx([1, 2])
    for text in ("a=1", "a=1,b=z", "a=1,b=2,c=3"):
        with pytest.raises(ValueError):
            parse_start(text, ["a", "b"])


def test_command_line(tmp_path, capsys):
    path = tmp_path / "数据.xlsx"
    pd.DataFrame({"t": X, "v": 8 * X / (3 + X)}).to_excel(path, index=False)
    command.main([str(path), "--formula", "a*x/(b+x)", "--start", "a=5,b=1"])
    assert "y = 8 * x / (3 + x)" in capsys.readouterr().out
    assert (tmp_path / "数据_fit.html").exists()
    with pytest.raises(SystemExit):
        command.main([str(path), "--formula", "a*x", "--model", "exp"])

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_line
import fit_plane
from least_squares import fit_linear, format_equation, read_columns


def noisy_plane(n=60):
    rng = np.random.default_rng(0)
    # x 很大、y 很小，顺便检查单位差别大的情况
    x = np.column_stack([rng.uniform(1000, 2000, n), rng.uniform(0, 0.01, n)])
    return x, 0.5 * x[:, 0] - 300 * x[:, 1] + 7 + rng.normal(0, 2, n)


def test_exact_plane():
    x = np.array([[0, 0], [1, 0], [0, 1], [2, 3]])
    fit = fit_linear(x, 2 * x[:, 0] - 3 * x[:, 1] + 4)
    assert fit.slopes == pytest.approx([2, -3])
    assert fit.intercept == pytest.approx(4)
    assert fit.r_squared == pytest.approx(1)


def test_line_matches_scipy():
    rng = np.random.default_rng(1)
    x = rng.uniform(-10, 10, 30)
    y = -1.5 * x + 4 + rng.normal(0, 1, 30)
    fit = fit_linear(x[:, None], y)
    expected = stats.linregress(x, y)
    assert fit.slopes[0] == pytest.approx(expected.slope)
    assert fit.intercept == pytest.approx(expected.intercept)
    assert fit.slope_errors[0] == pytest.approx(expected.stderr)
    assert fit.intercept_error == pytest.approx(expected.intercept_stderr)
    assert fit.r_squared == pytest.approx(expected.rvalue**2)
    # x = 0 处拟合值的误差就是截距的误差
    assert fit.mean_error([[0]])[0] == pytest.approx(fit.intercept_error)


def test_plane_matches_textbook_formula():
    x, z = noisy_plane()
    fit = fit_linear(x, z)
    design = np.column_stack([x, np.ones(len(x))])
    inverse = np.linalg.inv(design.T @ design)
    coef = inverse @ design.T @ z
    variance = np.sum((z - design @ coef) ** 2) / (len(z) - 3)
    errors = np.sqrt(variance * np.diag(inverse))
    assert [*fit.slopes, fit.intercept] == pytest.approx(coef, rel=1e-6)
    assert [*fit.slope_errors, fit.intercept_error] == pytest.approx(errors, rel=1e-6)


def test_confidence_interval_covers_true_value_about_95_percent():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 10, (8, 2))
    hits = 0
    for _ in range(1000):
        fit = fit_linear(x, x @ [2, -1] + 3 + rng.normal(0, 1, 8))
        hits += abs(fit.slopes[0] - 2) < fit.t_value * fit.slope_errors[0]
    assert 0.93 < hits / 1000 < 0.97


def test_no_uncertainty_without_spare_points():
    fit = fit_linear([[0], [1]], [1, 3])
    assert fit.slopes[0] == pytest.approx(2)
    assert np.isnan(fit.slope_errors[0]) and np.isnan(fit.t_value)


@pytest.mark.parametrize("x, y", [
    ([[1]], [2]),
    ([[3], [3], [3]], [1, 2, 3]),
    ([[1], [2]], [1]),
    ([[0, 0], [1, 2], [2, 4], [3, 6]], [1, 2, 3, 5]),
])
def test_rejects_data_without_a_unique_fit(x, y):
    with pytest.raises(ValueError):
        fit_linear(x, y)


def test_equation_signs():
    x = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    fit = fit_linear(x, 2 * x[:, 0] - 3 * x[:, 1] - 4)
    assert format_equation(fit, "z", ["x", "y"]) == "z = 2x - 3y - 4"


def test_read_named_columns_and_skip_bad_rows(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"备注": list("abcd"), "温度": [1, 2, None, 4],
                  "长度": [2, "坏", 6, 8]}).to_excel(path, index=False)
    data, columns, skipped = read_columns(path, ["温度", "长度"])
    assert data.tolist() == [[1, 2], [4, 8]]
    assert (columns, skipped) == (["温度", "长度"], 2)
    with pytest.raises(ValueError, match="找不到列"):
        read_columns(path, ["没有", "长度"])
    with pytest.raises(ValueError, match="用了两次"):
        read_columns(path, ["长度", "长度"])


def test_line_command(tmp_path, capsys):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": [0, 1, 2, 3], "y": [1, 3.1, 4.9, 7]}).to_excel(path, index=False)
    fit_line.main([str(path)])
    out = capsys.readouterr().out
    assert "y = 1.98x + 1.03" in out and "95% 置信区间" in out
    assert (tmp_path / "data_fit.png").exists()


def test_plane_command(tmp_path, capsys):
    path = tmp_path / "data.xlsx"
    x, z = noisy_plane()
    pd.DataFrame({"x": x[:, 0], "y": x[:, 1], "z": z}).to_excel(path, index=False)
    fit_plane.main([str(path)])
    out = capsys.readouterr().out
    assert "z = " in out and "c = " in out
    assert (tmp_path / "data_fit.png").exists()


def test_two_points_command_says_no_uncertainty(tmp_path, capsys):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": [0, 1], "y": [1, 3]}).to_excel(path, index=False)
    fit_line.main([str(path)])
    assert "无法估计不确定度" in capsys.readouterr().out


def test_missing_file_reports_error(tmp_path):
    with pytest.raises(SystemExit, match="错误"):
        fit_line.main([str(tmp_path / "missing.xlsx")])

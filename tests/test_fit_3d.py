import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_line_3d
import fit_plane
import fit_surface as surfaces
from fit_surface import fit_surface, surface_terms, term_name, term_values
from least_squares import fit_linear

RNG = np.random.default_rng(0)
X, Y = RNG.uniform(0, 10, (2, 80))
NOISE = RNG.normal(0, 0.5, 80)


def test_surface_terms():
    assert [term_name(t) for t in surface_terms(2, 2)] == ["x²", "xy", "y²", "x", "y"]
    assert [term_name(t) for t in surface_terms(3, 1)] == ["x³", "x²y", "x²", "xy", "x", "y"]
    with pytest.raises(ValueError):
        surface_terms(5, 1)


def test_surface_matches_textbook_formula():
    z = 0.5 * X**2 - 0.3 * X * Y + 0.2 * Y**2 + X - 2 * Y + 3 + NOISE
    fit = fit_surface(np.column_stack([X, Y, z]))
    design = np.column_stack([X**2, X * Y, Y**2, X, Y, np.ones(80)])
    inverse = np.linalg.inv(design.T @ design)
    coef = inverse @ design.T @ z
    variance = np.sum((z - design @ coef) ** 2) / (80 - 6)
    assert fit.params == pytest.approx(coef, rel=1e-6)
    assert fit.errors == pytest.approx(np.sqrt(variance * np.diag(inverse)), rel=1e-6)


def test_first_degree_surface_is_plane():
    data = np.column_stack([X, Y, 2 * X - Y + NOISE])
    assert fit_surface(data, 1, 1).params == pytest.approx(fit_linear(data[:, :2], data[:, 2]).params)


def test_surface_is_accurate_for_years():
    years, months = (g.ravel() for g in np.meshgrid(np.arange(1950.0, 2025), np.arange(1.0, 13)))
    z = 0.01 * (years - 1990) ** 2 + 0.02 * (years - 1990) * months - months**2
    fit = fit_surface(np.column_stack([months, years, z]))
    fitted = fit.predict(term_values(np.column_stack([months, years]), surface_terms(2, 2)))
    assert fitted == pytest.approx(z, abs=1e-5)


def test_surface_rejects_too_few_x_values():
    x = np.repeat([1.0, 2.0], 40)  # 只有两个不同的 x，定不出二次项
    with pytest.raises(ValueError, match="降低次数"):
        fit_surface(np.column_stack([x, Y, NOISE]))


def test_line_3d_recovers_line():
    x = np.arange(5.0)
    fit_y, fit_z = fit_line_3d.fit_line_3d(np.column_stack([x, 2 * x + 1, -3 * x + 4]))
    assert fit_y.params == pytest.approx([2, 1])
    assert fit_z.params == pytest.approx([-3, 4])


@pytest.mark.parametrize("module, expected", [
    (fit_line_3d, "d = "), (fit_plane, "c = "), (surfaces, "常数项 = "),
])
def test_commands(tmp_path, capsys, module, expected):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": X, "y": Y, "z": X * Y + NOISE}).to_excel(path, index=False)
    module.main([str(path)])
    assert expected in capsys.readouterr().out
    assert (tmp_path / "data_fit.png").exists()
    html = (tmp_path / "data_fit.html").read_text(encoding="utf-8")
    assert "Least-squares" in html and "<script src=" not in html  # 没有网络也能打开

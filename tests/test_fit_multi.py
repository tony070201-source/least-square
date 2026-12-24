import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_multi as command
from fit_multi import added_variable, inflation, overall_test
from fitting import fit_linear

EXAMPLE = Path(__file__).parents[1] / "examples" / "multi.xlsx"


def test_matches_statsmodels():
    # 参考值来自 statsmodels 的 OLS 和 variance_inflation_factor
    values = pd.read_excel(EXAMPLE).to_numpy(dtype=float)
    x, y = values[:, :3], values[:, 3]
    fit = fit_linear(x, y)
    assert fit.params == pytest.approx([2.93437938, -2.06441185, 1.5411251, 46.9405281])
    assert fit.errors == pytest.approx([0.04964813, 0.1621902, 0.23077059, 6.52637579])
    f, p, adjusted = overall_test(fit)
    assert f == pytest.approx(1204, abs=1)
    assert p == pytest.approx(8.31e-51, rel=0.01)
    assert adjusted == pytest.approx(0.984, abs=5e-4)
    assert inflation(x) == pytest.approx([1.03042578, 1.00371194, 1.03098663])


def test_added_variable_slope_is_the_coefficient():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 3))
    x[:, 1] += x[:, 0]
    y = x @ [1, -2, 3] + rng.normal(size=30)
    fit = fit_linear(x, y)
    for i in range(3):
        across, up = added_variable(x, y, i, fit.weights)
        assert across @ up / (across @ across) == pytest.approx(fit.slopes[i])


def test_command_line(tmp_path, capsys):
    output = tmp_path / "out.png"
    command.main([str(EXAMPLE), "--output", str(output)])
    out = capsys.readouterr().out
    assert "调整后的 R²" in out and "VIF" in out
    assert "楼层 的影响" in output.with_suffix(".html").read_text(encoding="utf-8")
    command.main([str(EXAMPLE), "--output", str(output), "--y", "房价(万元)", "--x", "楼层"])
    assert "数据点：60" in capsys.readouterr().out


def test_warns_about_repeated_variables(tmp_path, capsys):
    rng = np.random.default_rng(0)
    a = rng.normal(size=40)
    b = a + rng.normal(0, 0.01, 40)
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"a": a, "b": b, "y": a + rng.normal(size=40)}).to_excel(path, index=False)
    command.main([str(path)])
    assert "! 自变量是否互相重复" in capsys.readouterr().out


def test_text_column_gives_a_clear_message(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"城市": list("甲乙丙丁"), "x": [1, 2, 3, 5], "y": [1, 2, 3, 4]}).to_excel(
        path, index=False)
    with pytest.raises(SystemExit, match="城市.*没有数字"):
        command.main([str(path)])


def test_robust_line_3d(tmp_path, capsys):
    import fit_line_3d

    x = np.arange(20.0)
    y = 2 * x + 1 + np.random.default_rng(0).normal(0, 0.1, 20)
    y[5] = 100
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": x, "y": y, "z": -x + 0.01 * np.sin(x)}).to_excel(path, index=False)
    fit_line_3d.main([str(path), "--robust"])
    assert "稳健拟合" in capsys.readouterr().out


def test_every_warning_is_marked(tmp_path, capsys):
    # 误差随 y 变大，而且不服从正态分布
    x = np.linspace(1, 10, 200)
    noise = np.random.default_rng(0).standard_t(2, 200) * x
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": x, "y": 5 * x + noise}).to_excel(path, index=False)
    command.main([str(path)])
    out = capsys.readouterr().out
    assert "! 误差大小是否一致" in out and "! 误差是否服从正态分布" in out
    assert "p < 0.001" in out and "p = 0.000" not in out

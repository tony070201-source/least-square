import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from fit_line import fit_line, format_equation, main, read_xy


def test_exact_line():
    fit = fit_line([0, 1, 2], [1, 3, 5])
    assert fit == pytest.approx((2, 1, 1))


def test_matches_numpy_on_noisy_data():
    rng = np.random.default_rng(0)
    x = rng.uniform(-10, 10, 50)
    y = -1.5 * x + 4 + rng.normal(0, 1, 50)
    fit = fit_line(x, y)
    assert (fit.slope, fit.intercept) == pytest.approx(np.polyfit(x, y, 1))
    assert fit.r_squared == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)


@pytest.mark.parametrize("x, y", [([1], [2]), ([3, 3], [1, 2]), ([1, 2], [1])])
def test_rejects_data_without_a_line(x, y):
    with pytest.raises(ValueError):
        fit_line(x, y)


def test_negative_intercept_format():
    assert format_equation(fit_line([0, 1], [-1, 1])) == "y = 2x - 1"


def test_read_named_columns_and_skip_bad_rows(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"备注": list("abcd"), "温度": [1, 2, None, 4],
                  "长度": [2, "坏", 6, 8]}).to_excel(path, index=False)
    x, y, x_name, y_name, skipped = read_xy(path, "温度", "长度")
    assert x.tolist() == [1, 4]
    assert y.tolist() == [2, 8]
    assert (x_name, y_name, skipped) == ("温度", "长度", 2)
    with pytest.raises(ValueError, match="找不到列"):
        read_xy(path, "没有", "长度")


def test_command_line(tmp_path, capsys):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": [0, 1, 2], "y": [1, 3, 5]}).to_excel(path, index=False)
    main([str(path)])
    assert "y = 2x + 1" in capsys.readouterr().out
    assert (tmp_path / "data_fit.png").exists()


def test_missing_file_reports_error(tmp_path):
    with pytest.raises(SystemExit, match="错误"):
        main([str(tmp_path / "missing.xlsx")])

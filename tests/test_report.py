import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import fit_curve
import fit_line
import fit_line_3d
import fit_plane
import fit_surface

RNG = np.random.default_rng(0)
X, Y = RNG.uniform(1, 10, (2, 12))


def run(module, tmp_path, table):
    path = tmp_path / "data.xlsx"
    table.to_excel(path, index=False)
    module.main([str(path)])
    html = (tmp_path / "data_fit.html").read_text(encoding="utf-8")
    # 画图的代码有几 MB，检查文字时先去掉
    return html, html[html.index('<main'):html.index('<div id="plot">')]


@pytest.mark.parametrize("module, columns, equations", [
    (fit_line, 2, 1), (fit_curve, 2, 1), (fit_line_3d, 3, 2), (fit_plane, 3, 1), (fit_surface, 3, 1),
])
def test_page_has_numbers_and_chart(tmp_path, module, columns, equations):
    table = pd.DataFrame({"x": X, "y": Y, "z": X + 2 * Y + RNG.normal(0, 1, 12)}).iloc[:, :columns]
    html, numbers = run(module, tmp_path, table)
    assert "<h1>data.xlsx</h1>" in numbers
    assert numbers.count('class="equation"') == equations
    assert numbers.count("95% 置信区间") == equations
    rows = numbers[numbers.index('id="data"'):]
    assert rows.count("<tr>") == 12 + 1  # 每个数据点一行，加上表头
    assert "Plotly.newPlot" in html and "<script src=" not in html  # 没有网络也能打开


def test_page_shows_fitted_value_and_residual(tmp_path):
    _, numbers = run(fit_line, tmp_path, pd.DataFrame({"x": [0, 1, 2], "y": [0, 3, 0]}))
    assert "<td>1</td><td>3</td><td>1</td><td>2</td>" in numbers


def test_column_names_are_escaped(tmp_path):
    table = pd.DataFrame({"<b>x</b>": [0, 1, 2], "a & b": [1, 3, 6]})
    _, numbers = run(fit_line, tmp_path, table)
    assert "&lt;b&gt;x&lt;/b&gt;" in numbers and "a &amp; b" in numbers
    assert "<b>x</b>" not in numbers


def test_page_without_uncertainty(tmp_path):
    _, numbers = run(fit_line, tmp_path, pd.DataFrame({"x": [0, 1], "y": [1, 3]}))
    assert "无法估计不确定度" in numbers and "nan" not in numbers

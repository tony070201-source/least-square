"""把拟合结果做成一个网页：左边是数字，右边是可以交互的图。"""

import json
import re
from html import escape
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go

BLUE = "#257de0"
ORANGE = "#f47230"
DATA_NAME = "数据"


class Section(NamedTuple):
    """一个方程的结果。空间直线有两个方程，其他拟合只有一个。"""

    equation: str
    names: list  # 各参数的名字
    fit: object
    column: int  # 因变量是 data 的第几列
    fitted: np.ndarray  # 每个数据点的拟合值


def report_path(output):
    """网页和图片放在一起，只是后缀不同。"""
    return output.with_suffix(".html")


def hover_text(columns):
    lines = [f"{escape(name)}: %{{{axis}}}" for name, axis in zip(columns, "xyz")]
    return "<br>".join(lines) + "<extra></extra>"


def _number(value, spec=".4g"):
    return f"{value:{spec}}" if np.isfinite(value) else "—"


def _table(header, rows, attributes=""):
    head = "".join(f"<th>{escape(str(cell))}</th>" for cell in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table {attributes}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _section_html(section):
    fit = section.fit
    rows = []
    for name, value, error in zip(section.names, fit.params, fit.errors):
        half = fit.t_value * error
        interval = f"{value - half:.4g} 到 {value + half:.4g}" if fit.dof > 0 else "—"
        rows.append([name, _number(value), _number(error, ".2g"), interval])
    table = _table(["参数", "数值", "标准误差", "95% 置信区间"], rows)
    note = "" if fit.dof > 0 else "<p>数据点太少，无法估计不确定度。</p>"
    return f"""<section>
<p class="equation">{escape(section.equation)}</p>
<dl><div><dt>R²</dt><dd>{_number(fit.r_squared, ".4f")}</dd></div>
<div><dt>残差标准差</dt><dd>{_number(fit.residual_std)}</dd></div></dl>
{table}{note}
</section>"""


def _data_html(data, columns, sections):
    header = list(columns)
    values = [*data.T]
    for section in sections:
        suffix = f"：{columns[section.column]}" if len(sections) > 1 else ""
        header += [f"拟合值{suffix}", f"残差{suffix}"]
        values += [section.fitted, data[:, section.column] - section.fitted]
    # 原始数据多保留几位，拟合值和残差四位就够
    specs = [".10g"] * data.shape[1] + [".4g"] * (2 * len(sections))
    rows = ([_number(value, spec) for value, spec in zip(row, specs)] for row in zip(*values))
    return _table(header, rows, 'id="data"')


def save_report(output, source, figure, data, columns, skipped, sections):
    """保存网页。图用的代码也写进文件里，没有网络也能打开。"""
    # 最后加一个空的点，选中数据时用它在图上做标记
    three_d = data.shape[1] == 3
    marker = ({"color": "#191919", "size": 11} if three_d else
              {"color": "#191919", "size": 15, "symbol": "circle-open", "line": {"width": 3}})
    empty = {"x": [None], "y": [None], "mode": "markers", "marker": marker,
             "showlegend": False, "hoverinfo": "skip"}
    figure.add_trace(go.Scatter3d(z=[None], **empty) if three_d else go.Scatter(**empty))
    figure.update_layout(
        template="plotly_white",
        font={"family": "Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        margin={"l": 0, "r": 0, "b": 0, "t": 50} if three_d else {"l": 70, "r": 20, "b": 60, "t": 50},
    )
    # 去掉工具栏里的“Share chart”，免得误点后把数据上传到 plotly 的网站
    chart = figure.to_html(
        full_html=False, include_plotlyjs=True, div_id="chart",
        default_width="100%", default_height="100%",
        config={"displaylogo": False, "responsive": True, "scrollZoom": True,
                "modeBarButtonsToRemove": ["sendChartToCloud"]},
    )
    count = f"{len(data)} 个数据点" + (f"，跳过 {skipped} 行无效数据" if skipped else "")
    values = {
        "SOURCE": escape(source),
        "COUNT": count,
        "SECTIONS": "".join(map(_section_html, sections)),
        "DATA": _data_html(data, columns, sections),
        "POINTS": json.dumps(data.tolist()),
        "DATA_NAME": json.dumps(DATA_NAME),
        "CHART": chart,
    }
    # 一次替换完，这样数据里碰巧出现的 %DATA% 之类文字不会被再替换
    page = re.sub(r"%([A-Z_]+)%", lambda match: values[match[1]], PAGE)
    report_path(output).write_text(page, encoding="utf-8")


PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>拟合结果：%SOURCE%</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; height: 100vh; display: grid; grid-template-columns: minmax(380px, 38%) 1fr;
  color: #191919; background: #fff;
  font: 15px/1.6 "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; }
#numbers { height: 100vh; display: flex; flex-direction: column; gap: 16px; padding: 20px;
  overflow-y: auto; border-right: 1px solid #ddd; }
#plot { height: 100vh; min-width: 0; padding: 12px; }
h1 { margin: 0; font-size: 18px; overflow-wrap: anywhere; }
h2 { margin: 0; font-size: 15px; }
p { margin: 0; }
.muted { color: #666; font-size: 13px; }
.equation { font-size: 18px; font-weight: 600; overflow-wrap: anywhere; }
dl { display: flex; gap: 32px; margin: 8px 0; }
dt { color: #666; font-size: 13px; }
dd { margin: 0; font-size: 20px; }
table { width: 100%; border-collapse: collapse; font-size: 13px;
  font-variant-numeric: tabular-nums; }
th, td { padding: 5px 8px; text-align: right; border-bottom: 1px solid #eee; }
th { color: #666; font-weight: 400; background: #fff; }
section th:first-child, section td:first-child { text-align: left; }
#rows { flex: 1 0 260px; overflow: auto; border: 1px solid #ddd; }
#rows th { position: sticky; top: 0; box-shadow: 0 1px #ddd; }
#rows tbody tr { cursor: pointer; }
#rows tbody tr:hover { background: #f3f7fd; }
#rows tbody tr:focus-visible { outline: 2px solid #257de0; outline-offset: -2px; }
#rows tbody tr.selected { background: #d6e6fb; }
@media (max-width: 900px) {
  body { display: block; height: auto; }
  #numbers { height: auto; border: 0; }
  #rows { flex: none; height: 300px; }
  #plot { height: 80vh; }
}
</style>
</head>
<body>
<main id="numbers">
<header><h1>%SOURCE%</h1><p class="muted">%COUNT%</p></header>
%SECTIONS%
<div><h2>数据</h2>
<p class="muted">点一行，图上会标出对应的点；点图上的点，这里会找到对应的行。</p></div>
<div id="rows">%DATA%</div>
</main>
<div id="plot">%CHART%</div>
<script>
window.addEventListener("load", () => {
  const points = %POINTS%;
  const chart = document.getElementById("chart");
  const rows = [...document.querySelectorAll("#data tbody tr")];
  const dataTrace = chart.data.findIndex((trace) => trace.name === %DATA_NAME%);
  const markTrace = chart.data.length - 1;
  let selected = null;

  // 窗口较窄时把三维图的镜头拉远一点，避免坐标轴的字被裁掉
  const ratio = chart.clientWidth / chart.clientHeight;
  if (chart.layout.scene && ratio < 1.1) {
    const { x, y, z } = chart.layout.scene.camera.eye;
    const far = 1.1 / ratio;
    Plotly.relayout(chart, { "scene.camera.eye": { x: x * far, y: y * far, z: z * far } });
  }

  function select(index) {
    if (index === selected) return;
    if (selected !== null) rows[selected].classList.remove("selected");
    selected = index;
    rows[index].classList.add("selected");
    const mark = {};
    points[index].forEach((value, i) => { mark["xyz"[i]] = [[value]]; });
    // 三维图重画时会再次触发点击事件，所以等这次点击处理完再重画
    setTimeout(() => Plotly.restyle(chart, mark, [markTrace]));
  }

  rows.forEach((row, index) => {
    row.tabIndex = 0;
    row.addEventListener("click", () => select(index));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter") select(index);
    });
  });
  chart.on("plotly_click", (event) => {
    const point = event.points.find((item) => item.curveNumber === dataTrace);
    if (!point) return;
    select(point.pointNumber);
    rows[point.pointNumber].scrollIntoView({ block: "center" });
  });
});
</script>
</body>
</html>
"""

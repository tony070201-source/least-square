"""把拟合结果做成一个网页：左边是数字，右边是可以交互的图。"""

import json
import re
from dataclasses import dataclass, field
from html import escape

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

BLUE = "#257de0"
ORANGE = "#f47230"
DATA_NAME = "数据"


@dataclass
class Section:
    """一个方程的结果。空间直线有两个方程，其他拟合只有一个。"""

    equation: str
    names: list  # 各参数的名字
    fit: object
    target: str  # 因变量的列名
    fitted: np.ndarray  # 每个数据点的拟合值
    statistics: list = field(default_factory=list)  # [(名称, 文字)]
    derived: list = field(default_factory=list)  # [(名称, 数值, 标准误差)]
    checks: list = field(default_factory=list)
    show_p: bool = False  # 是否显示“参数是否为 0”的 p 值
    extra: tuple = ()  # 参数表多加的一列：(列名, 每个参数的文字)


@dataclass
class Chart:
    title: str
    figure: go.Figure
    points: np.ndarray  # 每行数据在这张图上的位置，二维或三维


def report_path(output):
    """网页和图片放在一起，只是后缀不同。"""
    return output.with_suffix(".html")


def hover_text(columns):
    lines = [f"{escape(name)}: %{{{axis}}}" for name, axis in zip(columns, "xyz")]
    return "<br>".join(lines) + "<extra></extra>"


def number(value, spec=".4g"):
    return f"{value:{spec}}" if np.isfinite(value) else "—"


def html_table(header, rows, attributes=""):
    head = "".join(f"<th>{escape(str(cell))}</th>" for cell in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table {attributes}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def statistics_html(statistics):
    items = "".join(f"<div><dt>{escape(name)}</dt><dd>{escape(text)}</dd></div>"
                    for name, text in statistics)
    return f"<dl>{items}</dl>"


def checks_html(checks):
    marks = {True: ("ok", "✓"), False: ("warn", "!"), None: ("unknown", "?")}
    items = "".join(
        f'<li class="{marks[check.ok][0]}"><b>{marks[check.ok][1]}</b>'
        f"<span><strong>{escape(check.title)}</strong>：{escape(check.text)}</span></li>"
        for check in checks
    )
    return f'<ul class="checks">{items}</ul>' if checks else ""


def section_html(section):
    fit = section.fit
    header = ["参数", "数值", "标准误差", "95% 置信区间"] + (["p 值"] if section.show_p else [])
    header += list(section.extra[:1])
    rows = []
    for i, name in enumerate(section.names[:len(fit.params)]):
        value, error = fit.params[i], fit.errors[i]
        half = fit.quantile * error
        interval = f"{value - half:.4g} 到 {value + half:.4g}" if fit.has_errors else "—"
        row = [name, number(value), number(error, ".2g"), interval]
        if section.show_p:
            p = fit.p_values[i]
            row.append("< 0.001" if p < 0.001 else number(p, ".3f"))
        if section.extra:
            row.append(section.extra[1][i])
        rows.append(row)
    table = html_table(header, rows)
    if section.derived:
        table += html_table(["换算出的量", "数值", "标准误差"],
                            [[name, number(value), number(error, ".2g")]
                             for name, value, error in section.derived])
    notes = [] if fit.has_errors else ["数据点太少，无法估计不确定度。"]
    if section.show_p and fit.has_errors:
        notes.append("p 值检验“这个参数其实是 0”：小于 0.05 时，一般认为它确实不是 0。")
    notes = "".join(f'<p class="muted">{note}</p>' for note in notes)
    return f"""<section>
<p class="equation">{escape(section.equation)}</p>
{statistics_html(section.statistics)}{table}{notes}{checks_html(section.checks)}
</section>"""


def _data_html(data, sections, robust):
    header = list(data.columns)
    values = [*data.values.T]
    # 原始数据多保留几位，算出来的数四位就够
    specs = [".10g"] * len(values)
    for name, errors in ((data.x_errors_name, data.x_errors), (data.y_errors_name, data.y_errors)):
        if errors is not None:
            header.append(name)
            values.append(errors)
            specs.append(".10g")
    for section in sections:
        suffix = f"：{section.target}" if len(sections) > 1 else ""
        header += [f"拟合值{suffix}", f"残差{suffix}"]
        values += [section.fitted, section.fit.residuals]
        specs += [".4g", ".4g"]
        if robust:
            header.append(f"权重{suffix}")
            values.append(section.fit.weights)
            specs.append(".2f")
    return data_table(header, values, specs)


def data_table(header, values, specs):
    rows = ([number(value, spec) for value, spec in zip(row, specs)] for row in zip(*values))
    return html_table(header, rows, 'id="data"')


def _chart_html(chart, index):
    # 最后加一个空的点，选中数据时用它在图上做标记
    figure, three_d = chart.figure, chart.points.shape[1] == 3
    marker = ({"color": "#191919", "size": 11} if three_d else
              {"color": "#191919", "size": 15, "symbol": "circle-open", "line": {"width": 3}})
    empty = {"x": [None], "y": [None], "mode": "markers", "marker": marker,
             "showlegend": False, "hoverinfo": "skip"}
    figure.add_trace(go.Scatter3d(z=[None], **empty) if three_d else go.Scatter(**empty))
    margin = {"l": 0, "r": 0, "b": 0, "t": 50} if three_d else {"l": 70, "r": 20, "b": 60, "t": 50}
    figure.update_layout(
        template="plotly_white",
        font={"family": "Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        margin=margin,
    )
    # 去掉工具栏里的“Share chart”，免得误点后把数据上传到 plotly 的网站
    return figure.to_html(
        full_html=False, include_plotlyjs=False, div_id=f"chart-{index}",
        default_width="100%", default_height="100%",
        config={"displaylogo": False, "responsive": True, "scrollZoom": True,
                "modeBarButtonsToRemove": ["sendChartToCloud"]},
    )


def _points_json(points):
    rows = [[value if np.isfinite(value) else None for value in row] for row in points.tolist()]
    return json.dumps(rows)


def save_report(output, source, charts, data, sections, extra_html=""):
    """保存拟合结果的网页。extra_html 放在方程前面，比如模型排名。"""
    robust = any(section.fit.weighting in ("robust", "decay") for section in sections)
    count = f"{len(data.values)} 个数据点" + (
        f"，跳过 {data.skipped} 行无效数据" if data.skipped else "")
    write_page(output, source, count, extra_html + "".join(map(section_html, sections)),
               _data_html(data, sections, robust), charts)


def write_page(output, source, count, numbers_html, table_html, charts):
    """画图用的代码也写进文件里，没有网络也能打开。"""
    tabs = "".join(
        f'<button type="button" role="tab" aria-selected="{str(i == 0).lower()}">'
        f"{escape(chart.title)}</button>" for i, chart in enumerate(charts)
    )
    panels = "".join(
        f'<div class="panel{"" if i == 0 else " hidden"}" role="tabpanel">{_chart_html(chart, i)}</div>'
        for i, chart in enumerate(charts)
    )
    values = {
        "SOURCE": escape(source),
        "COUNT": escape(count),
        "NUMBERS": numbers_html,
        "DATA": table_html,
        "TABS": f'<div id="tabs" role="tablist">{tabs}</div>' if len(charts) > 1 else "",
        "PANELS": panels,
        "PLOTLY": get_plotlyjs(),
        "POINTS": "[" + ",".join(_points_json(chart.points) for chart in charts) + "]",
        "DATA_NAME": json.dumps(DATA_NAME),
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
body { margin: 0; height: 100vh; display: grid; grid-template-columns: minmax(400px, 40%) 1fr;
  color: #191919; background: #fff;
  font: 15px/1.6 "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; }
#numbers { height: 100vh; display: flex; flex-direction: column; gap: 16px; padding: 20px;
  overflow-y: auto; border-right: 1px solid #ddd; }
#numbers > * { flex-shrink: 0; }
#plot { height: 100vh; min-width: 0; padding: 12px; display: flex; flex-direction: column; }
#tabs { display: flex; flex-wrap: wrap; gap: 4px; border-bottom: 1px solid #ddd; margin-bottom: 8px; }
#tabs button { font: inherit; color: #666; background: none; border: 0; padding: 6px 14px;
  border-bottom: 3px solid transparent; cursor: pointer; }
#tabs button[aria-selected="true"] { color: #191919; border-color: #257de0; }
#panels { position: relative; flex: 1; min-height: 0; }
.panel { position: absolute; inset: 0; background: #fff; }
.panel.hidden { visibility: hidden; }
h1 { margin: 0; font-size: 18px; overflow-wrap: anywhere; }
h2 { margin: 0 0 4px; font-size: 15px; }
p { margin: 0; }
.muted { color: #666; font-size: 13px; }
.equation { font-size: 18px; font-weight: 600; overflow-wrap: anywhere; }
.advice { padding: 12px 14px; background: #f3f7fd; border-left: 4px solid #257de0; }
dl { display: flex; flex-wrap: wrap; gap: 4px 28px; margin: 8px 0; }
dt { color: #666; font-size: 13px; }
dd { margin: 0; font-size: 19px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 8px;
  font-variant-numeric: tabular-nums; }
th, td { padding: 5px 8px; text-align: right; border-bottom: 1px solid #eee; }
th { color: #666; font-weight: 400; background: #fff; }
section th:first-child, section td:first-child { text-align: left; }
.chosen { background: #fdeee6; font-weight: 600; }
details { font-size: 13px; color: #666; }
.checks { list-style: none; margin: 8px 0 0; padding: 0; font-size: 13px; }
.checks li { display: flex; gap: 8px; padding: 3px 0; }
.checks b { flex: 0 0 20px; height: 20px; line-height: 20px; text-align: center; color: #fff;
  border-radius: 50%; background: #767676; }
.checks .ok b { background: #008a17; }
.checks .warn b { background: #b34700; }
#rows { flex: 1 0 260px; overflow: auto; border: 1px solid #ddd; }
#rows th { position: sticky; top: 0; box-shadow: 0 1px #ddd; }
#rows tbody tr { cursor: pointer; }
#rows tbody tr:hover { background: #f3f7fd; }
#rows tbody tr:focus-visible, #tabs button:focus-visible {
  outline: 2px solid #257de0; outline-offset: -2px; }
#rows tbody tr.selected { background: #d6e6fb; }
@media (max-width: 900px) {
  body { display: block; height: auto; }
  #numbers { height: auto; border: 0; }
  #rows { flex: none; height: 300px; }
  #plot { height: 80vh; }
}
</style>
<script>%PLOTLY%</script>
</head>
<body>
<main id="numbers">
<header><h1>%SOURCE%</h1><p class="muted">%COUNT%</p></header>
%NUMBERS%
<div><h2>数据</h2>
<p class="muted">点一行，图上会标出对应的点；点图上的点，这里会找到对应的行。</p></div>
<div id="rows">%DATA%</div>
</main>
<div id="plot">%TABS%<div id="panels">%PANELS%</div></div>
<script>
window.addEventListener("load", () => {
  const points = %POINTS%;
  const charts = points.map((_, i) => document.getElementById(`chart-${i}`));
  const rows = [...document.querySelectorAll("#data tbody tr")];
  let selected = null;

  function select(index) {
    if (index === selected) return;
    if (selected !== null) rows[selected].classList.remove("selected");
    selected = index;
    rows[index].classList.add("selected");
    // 三维图重画时会再次触发点击事件，所以等这次点击处理完再重画
    setTimeout(() => charts.forEach((chart, i) => {
      const mark = {};
      points[i][index].forEach((value, axis) => { mark["xyz"[axis]] = [[value]]; });
      Plotly.restyle(chart, mark, [chart.data.length - 1]);
    }));
  }

  rows.forEach((row, index) => {
    row.tabIndex = 0;
    row.addEventListener("click", () => select(index));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter") select(index);
    });
  });

  charts.forEach((chart) => {
    const dataTrace = chart.data.findIndex((trace) => trace.name === %DATA_NAME%);
    chart.on("plotly_click", (event) => {
      const point = event.points.find((item) => item.curveNumber === dataTrace);
      if (!point) return;
      select(point.pointNumber);
      rows[point.pointNumber].scrollIntoView({ block: "center" });
    });
    // 窗口较窄时把三维图的镜头拉远一点，避免坐标轴的字被裁掉
    const ratio = chart.clientWidth / chart.clientHeight;
    if (chart.layout.scene && ratio < 1.1) {
      const { x, y, z } = chart.layout.scene.camera.eye;
      const far = 1.1 / ratio;
      Plotly.relayout(chart, { "scene.camera.eye": { x: x * far, y: y * far, z: z * far } });
    }
  });

  const tabs = [...document.querySelectorAll("#tabs button")];
  const panels = [...document.querySelectorAll(".panel")];
  tabs.forEach((tab, index) => tab.addEventListener("click", () => {
    tabs.forEach((item, i) => item.setAttribute("aria-selected", i === index));
    panels.forEach((panel, i) => panel.classList.toggle("hidden", i !== index));
  }));
});
</script>
</body>
</html>
"""

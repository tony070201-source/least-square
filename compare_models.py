"""不知道用哪种曲线时，把常见的模型都试一遍，排出名次并说明理由。

用法：
    python compare_models.py examples/compare.xlsx
    python compare_models.py 数据.xlsx --x 时间 --y 温度
    python compare_models.py 数据.xlsx --yerr 误差

排名看 AICc：拟合得越好分数越低，参数越多分数越高。所以多加参数只有在确实有用时才划算，
不会像 R² 那样，多项式次数越高越好看。
"""

import argparse
from dataclasses import dataclass
from html import escape

import numpy as np
import plotly.graph_objects as go

from curves import CURVES, MODELS, curve_title, derived_values, format_curve, prepare_curve
from fitting import EQUAL, Fit
from least_squares import (add_common_arguments, add_weight_arguments, choose_weighting,
                           friendly_errors, load_data, output_path, say)
from plot_2d import line_grid, save_fit_plot
from report import Chart
from results import finish, make_section

CLOSE = 2  # AICc 相差不到 2，一般认为分不出好坏
OTHER_COLORS = ["#6a4ce2", "#00b894", "#ee7fac"]


@dataclass
class Candidate:
    title: str
    model: str
    fit: Fit
    cv_error: float  # 交叉验证误差：用没参与拟合的点来检验
    score: float  # AICc，加上挑选位置的代价
    difference: float = 0.0  # 和第一名的 score 差距
    share: float = 0.0  # 在这些模型里，它是最好的一个的可能性


def search_cost(model, x):
    """正弦和高斯峰会在很多频率或位置里挑最像的一个，纯粹的随机误差里也总能挑出一个来。

    挑选的范围越大，越容易碰巧拟合得好，所以按可选位置的个数加分。
    """
    if model in CURVES and CURVES[model].searches:
        return 2 * np.log(len(np.unique(x)))
    return 0.0


def cross_validate(refit, y, weights, folds=10):
    """轮流留出一部分点不参与拟合，看预测得准不准。"""
    n = len(y)
    order = np.random.default_rng(0).permutation(n)
    errors = np.empty(n)
    for fold in np.array_split(order, min(folds, n)):
        used = weights.copy()
        used[fold] = 0
        errors[fold] = y[fold] - refit(used)[fold]
    return float(np.sqrt(np.average(errors**2, weights=weights)))


def compare(x, y, weighting=EQUAL):
    """返回 (按 AICc 排好名次的模型, [(不能用的模型, 原因)])。"""
    options = [("poly", degree) for degree in range(5)]
    options += [(model, 2) for model in MODELS if model != "poly"]
    candidates, rejected = [], []
    for model, degree in options:
        title = curve_title(model, degree)
        try:
            fit, refit = prepare_curve(x, y, model, degree, weighting)
            if not np.isfinite(fit.aicc):
                raise ValueError("数据点太少，不够比较这么多参数的模型")
        except ValueError as error:
            rejected.append((title, str(error)))
            continue
        try:
            cv_error = cross_validate(refit, y, fit.weights)
        except ValueError:  # 少了几个点就拟合不出来，说明结果不稳定
            cv_error = float("nan")
        candidates.append(Candidate(title, model, fit, cv_error, fit.aicc + search_cost(model, x)))
    if not candidates:
        raise ValueError("数据点太少，没有模型可以比较，至少需要 5 个点")

    candidates.sort(key=lambda item: item.score)
    best = candidates[0].score
    for item in candidates:
        item.difference = item.score - best
    shares = np.exp([-item.difference / 2 for item in candidates])
    for item, share in zip(candidates, shares / shares.sum()):
        item.share = float(share)
    return candidates, rejected


def recommend(candidates):
    """差距很小的几个模型里选最简单的。返回 (推荐的模型, 理由)。"""
    close = [item for item in candidates if item.difference < CLOSE]
    # 参数一样多时，直线（MODELS 里的第一种）最好解释，其余按名次
    chosen = min(close, key=lambda item: (len(item.fit.params), item.model != "poly", item.difference))
    others = [item.title for item in close if item is not chosen]
    if chosen.model == "poly" and len(chosen.fit.params) == 1:
        reason = "加上 x 之后并没有明显拟合得更好，所以从这份数据看不出 x 对 y 有影响。"
    elif others:
        reason = (f"它和{'、'.join(others)}的 AICc 相差不到 {CLOSE}，分不出好坏，所以选最简单的。"
                  "如果这门学科的道理支持另一个，就用那一个。")
    elif len(candidates) > 1:
        second = next(item for item in candidates if item is not chosen)
        reason = f"它的 AICc 比第二名（{second.title}）低 {second.difference:.1f}，优势明显。"
    else:
        reason = "只有它能用这份数据拟合。"
    return chosen, reason


def ranking_html(candidates, rejected, chosen, reason, sound):
    rows = "".join(
        f"<tr{' class=chosen' if item is chosen else ''}><td>{i}. {escape(item.title)}</td>"
        f"<td>{len(item.fit.params)}</td><td>{abs(item.fit.r_squared):.4f}</td>"
        f"<td>{item.difference:.1f}</td><td>{item.share:.0%}</td>"
        f"<td>{'不稳定' if np.isnan(item.cv_error) else f'{item.cv_error:.4g}'}</td></tr>"
        for i, item in enumerate(candidates, start=1)
    )
    skipped = "".join(f"<li>{escape(title)}：{escape(why)}</li>" for title, why in rejected)
    skipped = f"<details><summary>没有参加比较的模型</summary><ul>{skipped}</ul></details>" \
        if rejected else ""
    warning = "" if sound else \
        "<p>注意：下面的残差检查发现了问题，说明这些模型里最好的一个也不一定合适。</p>"
    return f"""<div class="advice"><p class="equation">推荐：{escape(chosen.title)}</p>
<p>{escape(reason)}</p>{warning}</div>
<section><h2>模型排名</h2>
<table><thead><tr><th>模型</th><th>参数个数</th><th>R²</th><th>AICc 差距</th>
<th>可能性</th><th>交叉验证误差</th></tr></thead><tbody>{rows}</tbody></table>
<p class="muted">AICc 差距越小越好；正弦和高斯峰要从很多频率或位置里挑，容易碰巧，所以另外加了分。可能性是在这几个模型里，它最好的机会。交叉验证误差是预测没见过的点时的典型误差。</p>
{skipped}</section>"""


def comparison_chart(data, candidates, chosen, chart):
    """在推荐模型的图上加上其他模型的曲线，名次靠后的默认隐藏，点图例可以显示。"""
    x = line_grid(data.values[:, 0])
    others = [item for item in candidates if item is not chosen]
    traces = []
    for i, item in enumerate(others):
        close = i < len(OTHER_COLORS)
        traces.append(go.Scatter(
            x=x, y=item.fit.predict(x), mode="lines", name=item.title,
            line={"color": OTHER_COLORS[i] if close else "#999999", "width": 2, "dash": "dash"},
            visible=True if close else "legendonly",
            hovertemplate="x: %{x:.4g}<br>y: %{y:.4g}<extra></extra>",
        ))
    figure = go.Figure([*traces, *chart.figure.data], chart.figure.layout)
    return Chart("模型比较", figure, chart.points)


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(description="比较常见的模型，推荐最合适的一个")
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列")])
    add_weight_arguments(parser, robust=False)
    args = parser.parse_args(argv)

    data = load_data(args, [args.x, args.y])
    x, y = data.values.T
    candidates, rejected = compare(x, y, choose_weighting(args, data))
    chosen, reason = recommend(candidates)
    equation = format_curve(chosen.fit.params, chosen.model)
    output = output_path(args)
    chart = save_fit_plot(data, chosen.fit, equation, output, label="Recommended model",
                          name=f"推荐：{chosen.title}")
    section = make_section(
        equation, "abcdefg", chosen.fit, data.columns[1], y - chosen.fit.residuals, x,
        derived=derived_values(chosen.fit, chosen.model), show_p=chosen.model in ("poly", "log"),
    )
    sound = all(check.ok is not False for check in section.checks)
    say(f"推荐：  {chosen.title}")
    say(f"理由：  {reason}")
    say("排名：  （AICc 差距越小越好）")
    for i, item in enumerate(candidates, start=1):
        say(f"  {i}. {item.title}：AICc 差距 {item.difference:.1f}，R² = {abs(item.fit.r_squared):.4f}")
    finish(args, output, data, [section],
           [comparison_chart(data, candidates, chosen, chart)], x, data.columns[0],
           ranking_html(candidates, rejected, chosen, reason, sound))


if __name__ == "__main__":
    main()

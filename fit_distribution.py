"""从 Excel 读取一列数据，找出它服从哪种概率分布，并估计分布的参数。

用法：
    python fit_distribution.py examples/distributions.xlsx --sheet 身高
    python fit_distribution.py 数据.xlsx --column 成绩 --dist normal
    python fit_distribution.py 数据.xlsx --column 命中 --trials 10       二项分布，每次试 10 回
    python fit_distribution.py 数据.xlsx --column 成绩 --between 60 80   数值在 60 到 80 之间的概率

可选的分布（--dist），默认自动比较：
    连续：normal 正态，lognormal 对数正态，exponential 指数，gamma 伽马，weibull 韦布尔，
          uniform 均匀，t，beta 贝塔
    离散：binomial 二项，poisson 泊松，geometric 几何，nbinom 负二项，randint 离散均匀
"""

import argparse
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy import stats

from diagnostics import Check
from distributions import (DISTRIBUTIONS, NAMES, binomial, chi_square_test, compare,
                           fit_distribution, ks_test, recommend)
from equations import p_text
from least_squares import (add_common_arguments, friendly_errors, output_path,
                           plot_fonts, read_columns, say, source_name)
from plot_2d import scatter_trace, style_axes
from report import (BLUE, ORANGE, Chart, checks_html, data_table, hover_text, html_table, number,
                    report_path, statistics_html, write_page)

OTHER_COLORS = ("#4a3aa7", "#1baf7a", "#e87ba4")


def describe(x):
    """描述统计。标准差用 n - 1 计算。"""
    return [("平均值", f"{np.mean(x):.4g}"), ("标准差", f"{np.std(x, ddof=1):.4g}"),
            ("中位数", f"{np.median(x):.4g}"), ("最小值", f"{np.min(x):.4g}"),
            ("最大值", f"{np.max(x):.4g}"), ("偏度", f"{stats.skew(x):.3g}"),
            ("峰度", f"{stats.kurtosis(x):.3g}")]


def goodness(x, fit):
    """返回 (检查结果, 卡方检验的分组表)。"""
    title = "数据和分布是否相符"
    if fit.model.discrete:
        statistic, dof, p, groups = chi_square_test(x, fit)
        if dof <= 0:
            return Check(title, None, "分组太少，没法做卡方检验"), groups
        method = f"卡方检验 χ² = {statistic:.3g}，自由度 {dof}，{p_text(p)}"
    else:
        distance, p = ks_test(x, fit)
        groups = []
        method = f"KS 检验 D = {distance:.3g}，{p_text(p)}"
    text = "看不出明显的差别" if p >= 0.05 else "有明显的差别，这种分布可能不合适"
    return Check(title, bool(p >= 0.05), f"{text}（{method}）"), groups


def derived_values(fit):
    """由参数换算出的常用量。"""
    frozen = fit.frozen
    rows = [("分布的平均值", frozen.mean()), ("分布的标准差", frozen.std())]
    if fit.model is DISTRIBUTIONS["exponential"]:
        rows.append(("半衰期 ln2/λ", np.log(2) / fit.params[0]))
    return rows


def chance(fit, low, high):
    """数值在 low 到 high 之间的概率，包括两端。"""
    if low > high:
        raise ValueError("--between 的第一个数要小于第二个数")
    frozen = fit.frozen
    below = frozen.cdf(np.ceil(low) - 1) if fit.model.discrete else frozen.cdf(low)
    return float(frozen.cdf(high) - below)


def curve(fit, x):
    """画图用的 (横坐标, 概率密度或概率)。"""
    frozen = fit.frozen
    if fit.model.discrete:
        low = max(min(x.min(), frozen.ppf(0.001)), frozen.support()[0])
        values = np.arange(low, max(x.max(), frozen.ppf(0.999)) + 1)
        return values, frozen.pmf(values)
    margin = 0.15 * np.ptp(x)
    values = np.linspace(x.min() - margin, x.max() + margin, 500)
    if fit.model is DISTRIBUTIONS["uniform"]:  # 让两边的跳变是竖直的
        values = np.sort(np.concatenate([values, fit.params, np.nextafter(
            fit.params, [-np.inf, np.inf])]))
    density = frozen.pdf(values)
    return values, np.where(np.isfinite(density), density, np.nan)


def shape_plot(ax, x, fit, others, name):
    """直方图和拟合出的分布。"""
    figure = go.Figure()
    whole = fit.model.discrete or np.all(x == np.round(x)) and np.ptp(x) <= 60
    if whole:
        middles, counts = np.unique(x, return_counts=True)
        heights, widths = counts / len(x), np.full(len(middles), 0.8)
    else:
        heights, edges = np.histogram(x, bins=min(len(np.histogram_bin_edges(x, "auto")) - 1, 60),
                                      density=True)
        middles, widths = (edges[1:] + edges[:-1]) / 2, np.diff(edges) * 0.97
    ax.bar(middles, heights, widths, color=BLUE, alpha=0.45, label="Data")
    figure.add_trace(go.Bar(x=middles, y=heights, width=widths, name="数据的比例",
                            marker={"color": BLUE, "opacity": 0.45},
                            hovertemplate=f"{escape(name)}: %{{x:.4g}}<br>%{{y:.4g}}<extra></extra>"))
    for i, other in enumerate(others):
        near = i < len(OTHER_COLORS)
        values, density = curve(other, x)
        figure.add_trace(go.Scatter(
            x=values, y=density, name=other.model.title,
            mode="lines+markers" if other.model.discrete else "lines", marker={"size": 5},
            line={"color": OTHER_COLORS[i] if near else "#999999", "width": 2, "dash": "dash"},
            visible=True if near and other.aicc - fit.aicc < 10 else "legendonly",
            hovertemplate="x: %{x:.4g}<br>%{y:.4g}<extra></extra>"))
    values, density = curve(fit, x)
    marker = "o" if fit.model.discrete else None
    ax.plot(values, density, color=ORANGE, linewidth=2, marker=marker, label="Fitted distribution")
    figure.add_trace(go.Scatter(
        x=values, y=density, name=fit.model.title, line={"color": ORANGE, "width": 3},
        mode="lines+markers" if fit.model.discrete else "lines", marker={"size": 8},
        hovertemplate="x: %{x:.4g}<br>%{y:.4g}<extra></extra>"))
    zeros = np.zeros(len(x))
    figure.add_trace(scatter_trace(x, zeros, f"{escape(name)}: %{{x}}<extra></extra>"))
    label = "概率" if fit.model.discrete else "概率密度"
    figure.update_layout(xaxis_title=name, yaxis_title=label, dragmode="pan")
    style_axes(ax, name, "Probability" if fit.model.discrete else "Probability density")
    ax.legend(frameon=False)
    return Chart("分布图", figure, np.column_stack([x, zeros]))


def cumulative_plot(ax, x, fit, name):
    """小于等于某个值的比例。"""
    order = np.sort(x)
    share = np.searchsorted(order, x, side="right") / len(x)
    values, _ = curve(fit, x)
    below = fit.frozen.cdf(values)
    shape = "hv" if fit.model.discrete else "linear"
    figure = go.Figure(go.Scatter(x=values, y=below, mode="lines", name=fit.model.title,
                                  line={"color": ORANGE, "width": 3, "shape": shape},
                                  hovertemplate="x: %{x:.4g}<br>%{y:.4g}<extra></extra>"))
    figure.add_trace(scatter_trace(x, share, hover_text([name, "累积比例"])))
    figure.update_layout(xaxis_title=name, yaxis_title="小于等于这个值的比例", dragmode="pan")
    if ax is not None:
        ax.plot(values, below, color=ORANGE, linewidth=2,
                drawstyle="steps-post" if fit.model.discrete else "default")
        ax.scatter(x, share, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
        style_axes(ax, name, "Cumulative probability")
    return Chart("累积分布图", figure, np.column_stack([x, share]))


def quantile_plot(ax, x, fit):
    """Q-Q 图：点越贴近直线，数据越像这种分布。"""
    rank = np.empty(len(x))
    rank[np.argsort(x, kind="stable")] = np.arange(1, len(x) + 1)
    expected = fit.frozen.ppf((rank - 0.5) / len(x))
    ends = np.array([min(expected.min(), x.min()), max(expected.max(), x.max())])
    ax.plot(ends, ends, color=ORANGE, linewidth=2)
    ax.scatter(expected, x, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    style_axes(ax, "Quantile of the fitted distribution", "Data")
    figure = go.Figure(go.Scatter(x=ends, y=ends, mode="lines", name="完全相符",
                                  line={"color": ORANGE, "width": 3}, hoverinfo="skip"))
    figure.add_trace(scatter_trace(expected, x, hover_text(["分布的分位数", "数据"])))
    figure.update_layout(xaxis_title=f"{fit.model.title}的分位数", yaxis_title="数据",
                         dragmode="pan")
    return Chart("Q-Q 图", figure, np.column_stack([expected, x]))


def save_plots(x, fit, others, name, path):
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        charts = [shape_plot(left, x, fit, others, name)]
        if fit.model.discrete:
            charts.append(cumulative_plot(right, x, fit, name))
        else:
            charts += [quantile_plot(right, x, fit), cumulative_plot(None, x, fit, name)]
        fig.savefig(path, dpi=200)
        plt.close(fig)
    return charts


def interval_text(low, high):
    return f"{low:.4g} 到 {high:.4g}" if np.isfinite([low, high]).all() else "—"


def ranking_html(fits, skipped, chosen):
    rows = "".join(
        f"<tr{' class=chosen' if fit is chosen else ''}><td>{i}. {escape(fit.model.title)}</td>"
        f"<td>{len(fit.params)}</td><td>{fit.aicc - fits[0].aicc:.1f}</td></tr>"
        for i, fit in enumerate(fits, start=1))
    why = "".join(f"<li>{escape(title)}：{escape(text)}</li>" for title, text in skipped)
    why = f"<details><summary>没有参加比较的分布</summary><ul>{why}</ul></details>" if why else ""
    return f"""<section><h2>分布排名</h2><table><thead><tr><th>分布</th><th>参数个数</th>
<th>AICc 差距</th></tr></thead><tbody>{rows}</tbody></table>
<p class="muted">AICc 差距越小越好。相差不到 2 时分不出好坏，这时推荐参数最少、最常用的分布。</p>{why}</section>"""


def explain(fits, chosen):
    close = [fit.model.title for fit in fits if fit is not chosen and fit.aicc - fits[0].aicc < 2]
    if close:
        return f"{'、'.join(close)}和它分不出好坏，这里选了更简单、更常用的一个。"
    return "它的 AICc 明显比其他分布小。" if len(fits) > 1 else "这种数据只适合这一种分布。"


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, [("column", "默认第一列")])
    parser.add_argument("--dist", choices=NAMES, help="指定一种分布，默认自动比较")
    parser.add_argument("--trials", type=int, metavar="n", help="二项分布的试验次数")
    parser.add_argument("--between", type=float, nargs=2, metavar=("下限", "上限"),
                        help="计算数值在这个范围内的概率")
    args = parser.parse_args(argv)
    if args.trials is not None and args.trials < 1:
        raise ValueError("--trials 必须是正整数")
    if args.dist == "binomial" and not args.trials:
        raise ValueError("二项分布要用 --trials 给出试验次数")

    values, (name,), dropped = read_columns(args.excel, [args.column], args.sheet)
    x = values[:, 0]
    if args.dist:
        model = binomial(args.trials) if args.dist == "binomial" else DISTRIBUTIONS[args.dist]
        fits, skipped = [fit_distribution(x, model)], []
        chosen = fits[0]
    else:
        fits, skipped = compare(x, args.trials)
        chosen = recommend(fits)
    check, groups = goodness(x, chosen)
    summary, derived = describe(x), derived_values(chosen)
    if args.between:
        low, high = args.between
        derived.append((f"在 {low:g} 到 {high:g} 之间的概率", chance(chosen, low, high)))
    output = output_path(args)
    charts = save_plots(x, chosen, [fit for fit in fits if fit is not chosen], name, output)

    params = [[symbol, number(value), number(error, ".2g"), interval_text(*interval)]
              for symbol, value, error, interval in
              zip(chosen.model.names, chosen.params, chosen.errors, chosen.intervals)]
    headline = "" if args.dist else (
        f'<div class="advice"><p class="equation">推荐：{escape(chosen.model.title)}</p>'
        f"<p>{escape(explain(fits, chosen))}</p></div>{ranking_html(fits, skipped, chosen)}")
    observed = "" if not groups else (
        "<details><summary>卡方检验的分组</summary>" + html_table(
            ["取值", "实际次数", "期望次数"],
            [[f"{a:g}" if a == b else f"{a:g} 到 {b:g}", f"{o:g}", f"{e:.1f}"]
             for a, b, o, e in groups]) + "</details>")
    page = f"""{headline}<section><p class="equation">{escape(chosen.model.title)}</p>
<p class="muted">{escape(chosen.model.meaning)}。</p>
{html_table(["参数", "数值", "标准误差", "95% 置信区间"], params)}
{html_table(["换算出的量", "数值"], [[title, number(value)] for title, value in derived])}
{checks_html([check])}{observed}</section>
<section><h2>描述统计</h2>{statistics_html(summary)}</section>"""
    table = data_table([name, "小于等于它的概率"], [x, chosen.frozen.cdf(x)], [".10g", ".4f"])
    count = f"{len(x)} 个数据" + (f"，跳过 {dropped} 行无效数据" if dropped else "")
    write_page(output, source_name(args), count, page, table, charts)

    say(f"数据：  {count}")
    say("描述统计：" + "，".join(f"{title} {text}" for title, text in summary))
    if not args.dist:
        say(f"推荐：  {chosen.model.title}。{explain(fits, chosen)}")
        for i, fit in enumerate(fits, start=1):
            say(f"  {i}. {fit.model.title}：AICc 差距 {fit.aicc - fits[0].aicc:.1f}")
    say(f"分布：  {chosen.model.title}（{chosen.model.meaning}）")
    for symbol, value, error, interval in params:
        say(f"  {symbol} = {value} ± {error}    95% 置信区间 {interval}")
    for title, value in derived:
        say(f"  {title} = {number(value)}")
    say(f"{'! ' if check.ok is False else '  '}{check.title}：{check.text}")
    say(f"图片：  {output}")
    say(f"网页：  {report_path(output)}（双击打开，左边看数字，右边看图）")


if __name__ == "__main__":
    main()

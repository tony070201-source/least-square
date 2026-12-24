"""二维图：数据和拟合曲线、残差图、正态 Q-Q 图。每个函数保存 PNG 或返回网页里用的图。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from diagnostics import normal_quantiles
from least_squares import plot_fonts
from report import BLUE, DATA_NAME, ORANGE, Chart, hover_text


def style_axes(ax, x_name, y_name):
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def scatter_trace(x, y, hover, **extra):
    return go.Scatter(
        x=x, y=y, mode="markers", name=DATA_NAME, hovertemplate=hover,
        marker={"color": BLUE, "size": 9, "line": {"color": "white", "width": 1.5}}, **extra,
    )


def line_grid(x):
    return np.linspace(x.min(), x.max(), 400)


def save_fit_plot(data, fit, equation, path, label="Least-squares line", name="拟合直线"):
    """画出数据点、拟合出的线和 95% 置信带。label 和 name 是图片和网页里的图例。"""
    x, y = data.values.T
    line_x = line_grid(x)
    line_y = fit.predict(line_x[:, None])
    bars, x_bars = data.y_errors, data.x_errors

    interactive = go.Figure()
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        if fit.has_errors:
            half = fit.quantile * fit.mean_error(line_x[:, None])
            ax.fill_between(line_x, line_y - half, line_y + half, color=ORANGE,
                            alpha=0.2, linewidth=0, label="95% confidence band")
            interactive.add_trace(go.Scatter(
                x=np.concatenate([line_x, line_x[::-1]]),
                y=np.concatenate([line_y - half, (line_y + half)[::-1]]),
                fill="toself", fillcolor="rgba(244, 114, 48, 0.2)", mode="lines",
                line={"width": 0}, name="95% 置信带", hoverinfo="skip",
            ))
        ax.plot(line_x, line_y, color=ORANGE, linewidth=2, label=label)
        if bars is not None:
            ax.errorbar(x, y, yerr=bars, xerr=x_bars, fmt="none", ecolor="#666666", elinewidth=1,
                        capsize=3, zorder=2.5)
        ax.scatter(x, y, s=64, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3,
                   label="Data")
        ax.set_title(f"{equation}    R² = {fit.r_squared:.4f}", loc="left")
        style_axes(ax, *data.columns)
        ax.legend(frameon=False)
        fig.savefig(path, dpi=200)
        plt.close(fig)

    interactive.add_trace(go.Scatter(
        x=line_x, y=line_y, mode="lines", name=name, line={"color": ORANGE, "width": 3},
        hovertemplate="x: %{x:.4g}<br>y: %{y:.4g}<extra></extra>",
    ))
    extra = {
        name: {"type": "data", "array": array, "color": "#666666", "thickness": 1}
        for name, array in (("error_y", bars), ("error_x", x_bars)) if array is not None
    }
    interactive.add_trace(scatter_trace(x, y, hover_text(data.columns), **extra))
    interactive.update_layout(xaxis_title=data.columns[0], yaxis_title=data.columns[1],
                              dragmode="pan")
    return Chart("拟合图", interactive, data.values)


def residual_path(path):
    return path.with_name(f"{path.stem}_residuals.png")


def save_residual_plots(sections, order, order_name, path):
    """残差图和正态 Q-Q 图。order 是残差图的横轴，None 表示用拟合值。"""
    charts = []
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, axes = plt.subplots(len(sections), 2, figsize=(11, 4.5 * len(sections)),
                                 layout="constrained", squeeze=False)
        for section, (left, right) in zip(sections, axes):
            standard = section.fit.standard_residuals
            across = section.fitted if order is None else order
            across_name = "拟合值" if order is None else order_name
            suffix = f"：{section.target}" if len(sections) > 1 else ""

            left.axhspan(-2, 2, color="#efefef", zorder=0)
            left.axhline(0, color=ORANGE, linewidth=2)
            left.scatter(across, standard, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
            style_axes(left, "Fitted value" if order is None else order_name,
                       "Standardized residual")
            left.set_title(f"Residuals ({section.target})", loc="left")
            charts.append(_residual_chart(across, standard, across_name, f"残差图{suffix}"))

            usable = np.isfinite(standard)
            expected = np.full(len(standard), np.nan)
            expected[usable] = normal_quantiles(standard[usable])
            ends = np.array([np.nanmin(expected), np.nanmax(expected)]) if usable.any() \
                else np.array([-2.0, 2.0])
            right.plot(ends, ends, color=ORANGE, linewidth=2)
            right.scatter(expected, standard, s=40, color=BLUE, edgecolor="white", linewidth=1,
                          zorder=3)
            style_axes(right, "Normal quantile", "Standardized residual")
            right.set_title("Normal Q-Q", loc="left")
            charts.append(_qq_chart(expected, standard, ends, f"正态 Q-Q 图{suffix}"))
        fig.savefig(residual_path(path), dpi=150)
        plt.close(fig)
    return charts


def _residual_chart(across, standard, across_name, title):
    figure = go.Figure()
    figure.add_hrect(y0=-2, y1=2, fillcolor="#efefef", line_width=0, layer="below")
    figure.add_hline(y=0, line={"color": ORANGE, "width": 3}, layer="below")
    figure.add_trace(scatter_trace(across, standard, hover_text([across_name, "标准化残差"])))
    figure.update_layout(
        xaxis_title=across_name, yaxis_title="标准化残差（灰色范围内应有约 95% 的点）",
        dragmode="pan",
    )
    return Chart(title, figure, np.column_stack([across, standard]))


def _qq_chart(expected, standard, ends, title):
    figure = go.Figure(go.Scatter(x=ends, y=ends, mode="lines", name="正态分布",
                                  line={"color": ORANGE, "width": 3}, hoverinfo="skip"))
    figure.add_trace(scatter_trace(expected, standard, hover_text(["正态分位数", "标准化残差"])))
    figure.update_layout(xaxis_title="正态分位数", yaxis_title="标准化残差（越贴近直线越像正态分布）",
                         dragmode="pan")
    return Chart(title, figure, np.column_stack([expected, standard]))

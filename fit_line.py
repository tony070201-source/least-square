"""从 Excel 读取二维数据，用最小二乘法拟合直线 y = a*x + b。

用法：
    python fit_line.py examples/line_2d.xlsx
    python fit_line.py 数据.xlsx --x 温度 --y 长度 --sheet Sheet1
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from least_squares import (add_common_arguments, format_equation, load_and_fit,
                           plot_fonts, print_page, print_report, source_name)
from report import (BLUE, DATA_NAME, ORANGE, Section, hover_text, report_path, save_report)


def save_plot(data, fit, equation, columns, path, label="Least-squares line", name="拟合直线"):
    """画出数据点、拟合出的线和 95% 置信带，保存成 PNG，并返回网页里用的图。

    label 和 name 是图片和网页里的图例。
    """
    x, y = data.T
    line_x = np.linspace(x.min(), x.max(), 200)
    line_y = fit.predict(line_x[:, None])

    interactive = go.Figure()
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        if fit.dof > 0:
            half = fit.t_value * fit.mean_error(line_x[:, None])
            ax.fill_between(line_x, line_y - half, line_y + half, color="#f47230",
                            alpha=0.2, linewidth=0, label="95% confidence band")
            interactive.add_trace(go.Scatter(
                x=np.concatenate([line_x, line_x[::-1]]),
                y=np.concatenate([line_y - half, (line_y + half)[::-1]]),
                fill="toself", fillcolor="rgba(244, 114, 48, 0.2)", mode="lines",
                line={"width": 0}, name="95% 置信带", hoverinfo="skip",
            ))
        ax.plot(line_x, line_y, color="#f47230", linewidth=2, label=label)
        ax.scatter(x, y, s=64, color="#257de0", edgecolor="white",
                   linewidth=1.5, zorder=3, label="Data")
        ax.set_title(f"{equation}    R² = {fit.r_squared:.4f}", loc="left")
        ax.set_xlabel(columns[0])
        ax.set_ylabel(columns[1])
        ax.grid(color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.savefig(path, dpi=200)
        plt.close(fig)

    interactive.add_trace(go.Scatter(
        x=line_x, y=line_y, mode="lines", name=name, line={"color": ORANGE, "width": 3},
        hovertemplate="x: %{x:.4g}<br>y: %{y:.4g}<extra></extra>",
    ))
    interactive.add_trace(go.Scatter(
        x=x, y=y, mode="markers", name=DATA_NAME, hovertemplate=hover_text(columns),
        marker={"color": BLUE, "size": 9, "line": {"color": "white", "width": 1.5}},
    ))
    interactive.update_layout(xaxis_title=columns[0], yaxis_title=columns[1], dragmode="pan")
    return interactive


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合直线")
    add_common_arguments(parser)
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    args = parser.parse_args(argv)

    data, columns, skipped, fit, output = load_and_fit(args, [args.x, args.y])
    equation = format_equation(fit, "y", ["x"])
    figure = save_plot(data, fit, equation, columns, output)
    save_report(output, source_name(args), figure, data, columns, skipped,
                [Section(equation, "ab", fit, 1, fit.predict(data[:, :1]))])
    print_report(fit, equation, skipped, output)
    print_page(report_path(output))


if __name__ == "__main__":
    main()

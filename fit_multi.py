"""从 Excel 读取数据，做多元线性回归 y = b1*x1 + b2*x2 + ... + 截距。

自变量可以有很多个，比如用面积、房龄和楼层预测房价。

用法：
    python fit_multi.py examples/multi.xlsx                         最后一列是 y，其他列都是 x
    python fit_multi.py 数据.xlsx --y 房价 --x 面积 房龄 楼层
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from diagnostics import Check
from equations import format_p
from fitting import fit_linear
from least_squares import (add_common_arguments, add_weight_arguments, choose_weighting,
                           format_equation, friendly_errors, load_data, output_path,
                           plot_fonts)
from plot_2d import scatter_trace, style_axes
from report import BLUE, ORANGE, Chart, hover_text
from results import finish, make_section

VIF_LIMIT = 10


def inflation(x):
    """方差膨胀因子（VIF）：1/(1 - R²)，R² 来自用其他自变量去拟合这个自变量。"""
    if x.shape[1] == 1:
        return np.ones(1)
    return np.diag(np.linalg.inv(np.corrcoef(x, rowvar=False)))


def overall_test(fit):
    """F 检验：所有斜率其实都是 0 吗？返回 (F, p, 调整后的 R²)。"""
    k = len(fit.slopes)
    f = (fit.r_squared / k) / max((1 - fit.r_squared) / fit.dof, 1e-300)
    adjusted = 1 - (1 - fit.r_squared) * (fit.count - 1) / fit.dof
    return f, stats.f.sf(f, k, fit.dof), adjusted


def added_variable(x, y, index, weights):
    """去掉其他自变量的影响后，剩下的 x 和 y。连线的斜率等于多元回归里的系数。"""
    others = np.column_stack([np.delete(x, index, axis=1), np.ones(len(y))])
    root = np.sqrt(weights)[:, None]
    both = np.column_stack([x[:, index], y])
    size = np.linalg.norm(others * root, axis=0)
    solution = np.linalg.lstsq(others * root / size, both * root)[0]
    return (both - others / size @ solution).T


def save_plots(data, fit, fitted, path):
    y = data.values[:, -1]
    target = data.columns[-1]
    ends = np.array([min(y.min(), fitted.min()), max(y.max(), fitted.max())])
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        ax.plot(ends, ends, color=ORANGE, linewidth=2, label="Perfect prediction")
        ax.scatter(fitted, y, s=64, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3,
                   label="Data")
        ax.set_title(f"Multiple linear regression    R² = {fit.r_squared:.4f}", loc="left")
        style_axes(ax, f"Fitted {target}", f"Actual {target}")
        ax.legend(frameon=False)
        fig.savefig(path, dpi=200)
        plt.close(fig)

    figure = go.Figure(go.Scatter(x=ends, y=ends, mode="lines", name="预测完全准确",
                                  line={"color": ORANGE, "width": 3}, hoverinfo="skip"))
    figure.add_trace(scatter_trace(fitted, y, hover_text(["拟合值", "实际值"])))
    figure.update_layout(xaxis_title=f"拟合值：{target}", yaxis_title=f"实际值：{target}",
                         dragmode="pan")
    charts = [Chart("实际值和拟合值", figure, np.column_stack([fitted, y]))]
    for i, name in enumerate(data.columns[:-1]):
        across, up = added_variable(data.values[:, :-1], y, i, fit.weights)
        ends = np.array([across.min(), across.max()])
        figure = go.Figure(go.Scatter(x=ends, y=fit.slopes[i] * ends, mode="lines",
                                      name=f"斜率 {fit.slopes[i]:.4g}",
                                      line={"color": ORANGE, "width": 3}, hoverinfo="skip"))
        names = [f"{name}（去掉其他自变量的影响）", f"{target}（去掉其他自变量的影响）"]
        figure.add_trace(scatter_trace(across, up, hover_text(names)))
        figure.update_layout(xaxis_title=names[0], yaxis_title=names[1], dragmode="pan",
                             showlegend=True)
        charts.append(Chart(f"{name} 的影响", figure, np.column_stack([across, up])))
    return charts


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, [("y", "默认最后一列")])
    parser.add_argument("--x", nargs="+", metavar="列名", help="一个或多个 x 的列名，默认是其他所有列")
    add_weight_arguments(parser)
    args = parser.parse_args(argv)

    columns = [str(name) for name in pd.read_excel(args.excel, sheet_name=args.sheet, nrows=0)]
    rest = [name for name in columns if name != args.yerr]
    if len(rest) < 2:
        raise ValueError("表格至少需要 2 列数据")
    target = args.y or rest[-1]
    names = args.x or [name for name in rest if name != target]
    data = load_data(args, [*names, target])
    x, y = data.values[:, :-1], data.values[:, -1]
    fit = fit_linear(x, y, choose_weighting(args, data))

    vif = inflation(x)
    statistics = []
    if fit.weighting == "equal" and fit.dof > 0 and np.isfinite(fit.r_squared):
        f, p, adjusted = overall_test(fit)
        statistics = [("调整后的 R²", f"{adjusted:.4f}"),
                      (f"F({len(names)}, {fit.dof:g})", f"{f:.4g}"), ("F 检验的 p 值", format_p(p))]
    repeated = [name for name, value in zip(names, vif) if value > VIF_LIMIT]
    check = Check(
        "自变量是否互相重复", not repeated,
        f"{'、'.join(repeated)} 和其他自变量高度相关（VIF 超过 {VIF_LIMIT}），单个系数不可靠"
        if repeated else f"没有严重的重复（VIF 都不超过 {VIF_LIMIT}）",
    )
    equation = format_equation(fit, target, [f"·{name}" for name in names])
    output = output_path(args)
    fitted = y - fit.residuals
    charts = save_plots(data, fit, fitted, output)
    section = make_section(
        equation, [*names, "截距"], fit, target, fitted, show_p=True, statistics=statistics,
        extra=("VIF", [*(f"{value:.3g}" for value in vif), "—"]), checks=[check],
    )
    finish(args, output, data, [section], charts)


if __name__ == "__main__":
    main()

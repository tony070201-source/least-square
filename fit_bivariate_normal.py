"""从 Excel 读取两列数据，拟合二元正态分布。

二元正态分布描述两个互相关联的量，比如身高和体重。它有五个参数：两个平均值、
两个标准差，以及相关系数 ρ。

用法：
    python fit_bivariate_normal.py examples/distributions.xlsx --sheet 身高体重
    python fit_bivariate_normal.py 数据.xlsx --x 身高 --y 体重
"""

import argparse
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy import stats

from diagnostics import Check
from distributions import CONFIDENCE, DISTRIBUTIONS, HIGH, fit_distribution
from least_squares import (add_common_arguments, format_equation, format_p, friendly_errors,
                           output_path, plot_fonts, read_columns, say, source_name)
from fitting import fit_linear
from plot_2d import scatter_trace, style_axes
from report import (BLUE, DATA_NAME, ORANGE, Chart, checks_html, data_table, hover_text,
                    html_table, number, report_path, write_page)

LEVELS = ((0.5, "solid"), (0.95, "dash"))


@dataclass(frozen=True)
class BivariateNormal:
    mean: np.ndarray
    sigma: np.ndarray
    rho: float
    errors: np.ndarray  # μx、μy、σx、σy、ρ 的标准误差
    intervals: np.ndarray
    p_value: float  # 检验 ρ = 0

    @property
    def cov(self):
        across = self.rho * self.sigma[0] * self.sigma[1]
        return np.array([[self.sigma[0] ** 2, across], [across, self.sigma[1] ** 2]])

    @property
    def params(self):
        return np.array([*self.mean, *self.sigma, self.rho])

    def density(self, points):
        return stats.multivariate_normal(self.mean, self.cov).pdf(points)

    def distance2(self, points):
        """马氏距离的平方：考虑了相关性以后，离中心有多远。"""
        gap = points - self.mean
        return np.sum(gap @ np.linalg.inv(self.cov) * gap, axis=1)

    def ellipse(self, share):
        """包含 share 这么多比例的椭圆。"""
        angle = np.linspace(0, 2 * np.pi, 200)
        circle = np.column_stack([np.cos(angle), np.sin(angle)])
        return self.mean + np.sqrt(stats.chi2.ppf(share, 2)) * circle @ np.linalg.cholesky(self.cov).T


def fit_bivariate_normal(points):
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n < 4:
        raise ValueError("至少需要 4 个有效的数据点")
    if np.any(np.ptp(points, axis=0) == 0):
        raise ValueError("有一列数据全部相同，无法拟合")
    singles = [fit_distribution(column, DISTRIBUTIONS["normal"]) for column in points.T]
    rho = float(np.corrcoef(points, rowvar=False)[0, 1])
    if 1 - abs(rho) < 1e-12:
        raise ValueError("两列数据完全在一条直线上，无法拟合二元正态分布")
    half = stats.norm.ppf(HIGH) / np.sqrt(n - 3)  # Fisher z 变换
    rho_interval = np.tanh([np.arctanh(rho) - half, np.arctanh(rho) + half])
    t = rho * np.sqrt((n - 2) / (1 - rho**2))
    return BivariateNormal(
        mean=points.mean(axis=0), sigma=points.std(axis=0), rho=rho,
        errors=np.array([single.errors[i] for i in range(2) for single in singles]
                        + [(1 - rho**2) / np.sqrt(n)]),
        intervals=np.array([single.intervals[i] for i in range(2) for single in singles]
                           + [rho_interval]),
        p_value=float(2 * stats.t.sf(abs(t), n - 2)),
    )


def mardia_test(points, fit):
    """Mardia 检验：数据的偏度和峰度像不像二元正态分布。返回两个 p 值。"""
    n = len(points)
    gap = points - fit.mean
    products = gap @ np.linalg.inv(fit.cov) @ gap.T
    skewness, kurtosis = np.mean(products**3), np.mean(np.diag(products) ** 2)
    correction = 3 * (n + 1) * (n + 3) / (n * (3 * (n + 1) - 6))  # 数据少时的修正
    p_skewness = stats.chi2.sf(n * correction * skewness / 6, 4)
    z = (kurtosis - 8 * (n - 1) / (n + 1)) / np.sqrt(64 / n)
    return float(p_skewness), float(2 * stats.norm.sf(abs(z)))


def save_plots(points, fit, columns, path):
    x, y = points.T
    title = f"Bivariate normal    ρ = {fit.rho:.3f}"
    figure = go.Figure()
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
        for share, dash in LEVELS:
            edge = fit.ellipse(share)
            ax.plot(*edge.T, color=ORANGE, linewidth=2,
                    linestyle="-" if dash == "solid" else "--", label=f"{share:.0%} region")
            figure.add_trace(go.Scatter(x=edge[:, 0], y=edge[:, 1], mode="lines",
                                        name=f"{share:.0%} 的数据在里面", hoverinfo="skip",
                                        line={"color": ORANGE, "width": 3, "dash": dash}))
        ax.scatter(x, y, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3, label="Data")
        ax.set_title(title, loc="left")
        style_axes(ax, *columns)
        ax.legend(frameon=False)
        fig.savefig(path, dpi=200)
        plt.close(fig)
    figure.add_trace(scatter_trace(x, y, hover_text(columns)))
    figure.update_layout(xaxis_title=columns[0], yaxis_title=columns[1], dragmode="pan")
    return [Chart("散点和椭圆", figure, points), density_chart(points, fit, columns),
            distance_chart(points, fit)]


def density_chart(points, fit, columns):
    reach = np.linspace(-3.2, 3.2, 60)
    grid_x, grid_y = np.meshgrid(fit.mean[0] + reach * fit.sigma[0],
                                 fit.mean[1] + reach * fit.sigma[1])
    density = fit.density(np.dstack([grid_x, grid_y]))
    heights = fit.density(points)
    figure = go.Figure(go.Surface(
        x=grid_x, y=grid_y, z=density, name="概率密度", showlegend=True, showscale=False,
        colorscale=[[0, "#fdeee6"], [1, ORANGE]], opacity=0.75,
        contours={"z": {"show": True, "color": "white", "start": density.max() / 8,
                        "end": density.max(), "size": density.max() / 8}},
        hovertemplate="x: %{x:.4g}<br>y: %{y:.4g}<br>密度: %{z:.3g}<extra></extra>"))
    figure.add_trace(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=heights, mode="markers", name=DATA_NAME,
        marker={"color": BLUE, "size": 4}, hovertemplate=hover_text([*columns, "概率密度"])))
    figure.update_layout(scene={
        "xaxis_title": columns[0], "yaxis_title": columns[1], "zaxis_title": "概率密度",
        "aspectmode": "cube",
        "camera": {"eye": {"x": 1.2, "y": -1.6, "z": 1.0}, "center": {"x": 0, "y": 0, "z": -0.15}},
    })
    return Chart("三维密度图", figure, np.column_stack([points, heights]))


def distance_chart(points, fit):
    distance = fit.distance2(points)
    rank = np.empty(len(points))
    rank[np.argsort(distance, kind="stable")] = np.arange(1, len(points) + 1)
    expected = stats.chi2.ppf((rank - 0.5) / len(points), 2)
    ends = np.array([0, max(expected.max(), distance.max())])
    figure = go.Figure(go.Scatter(x=ends, y=ends, mode="lines", name="完全相符",
                                  line={"color": ORANGE, "width": 3}, hoverinfo="skip"))
    figure.add_trace(scatter_trace(expected, distance, hover_text(["卡方分位数", "马氏距离²"])))
    figure.update_layout(xaxis_title="卡方分布（自由度 2）的分位数", yaxis_title="马氏距离的平方",
                         dragmode="pan")
    return Chart("Q-Q 图", figure, np.column_stack([expected, distance]))


@friendly_errors
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, [("x", "默认第一列"), ("y", "默认第二列")])
    args = parser.parse_args(argv)

    points, columns, dropped = read_columns(args.excel, [args.x, args.y], args.sheet)
    fit = fit_bivariate_normal(points)
    if len(points) >= 20:
        p_skewness, p_kurtosis = mardia_test(points, fit)
        ok = min(p_skewness, p_kurtosis) >= 0.025  # 做了两次检验，每次用一半的标准
        check = Check("数据和分布是否相符", ok, (
            "看不出明显的差别" if ok else "有明显的差别，二元正态分布可能不合适")
            + f"（Mardia 检验：偏度 p = {p_skewness:.3f}，峰度 p = {p_kurtosis:.3f}）")
    else:
        check = Check("数据和分布是否相符", None, "数据点太少，至少要 20 个点才能检查")

    names = [f"{columns[0]} 的平均值 μx", f"{columns[1]} 的平均值 μy",
             f"{columns[0]} 的标准差 σx", f"{columns[1]} 的标准差 σy", "相关系数 ρ"]
    rows = [[name, number(value), number(error, ".2g"), f"{low:.4g} 到 {high:.4g}"]
            for name, value, error, (low, high) in
            zip(names, fit.params, fit.errors, fit.intervals)]
    line = format_equation(fit_linear(points[:, :1], points[:, 1]), "y", ["x"])
    related = f"ρ 是否为 0 的检验：p {format_p(fit.p_value) if fit.p_value < 0.001 else f'= {fit.p_value:.3f}'}，" \
        + ("两个量确实相关" if fit.p_value < 0.05 else "看不出两个量相关")
    expected = f"已知 x 时，y 的平均值是 {line}，和最小二乘直线完全一样"
    output = output_path(args)
    charts = save_plots(points, fit, columns, output)
    page = f"""<section><p class="equation">二元正态分布，ρ = {fit.rho:.4g}</p>
{html_table(["参数", "数值", "标准误差", f"{CONFIDENCE:.0%} 置信区间"], rows)}
<p>{related}。</p><p>{expected}。</p>{checks_html([check])}</section>"""
    table = data_table([*columns, "马氏距离²"], [*points.T, fit.distance2(points)],
                       [".10g", ".10g", ".3g"])
    count = f"{len(points)} 个数据点" + (f"，跳过 {dropped} 行无效数据" if dropped else "")
    write_page(output, source_name(args), count, page, table, charts)

    say(f"数据：  {count}")
    for name, value, error, interval in rows:
        say(f"  {name} = {value} ± {error}    95% 置信区间 {interval}")
    say(f"  {related}")
    say(f"  {expected}")
    say(f"{'! ' if check.ok is False else '  '}{check.title}：{check.text}")
    say(f"图片：  {output}")
    say(f"网页：  {report_path(output)}（双击打开，左边看数字，右边看图）")


if __name__ == "__main__":
    main()

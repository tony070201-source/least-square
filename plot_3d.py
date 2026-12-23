"""三维图共用的部分：每次保存一张 PNG 和一个可以用鼠标转动的网页（HTML）。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from least_squares import fit_linear, plot_fonts

MANY_POINTS = 150


def _draw_points(ax, data, fitted):
    """画数据点和误差线。fitted 是每个点在拟合结果上对应的位置。"""
    x, y, z = data.T
    many = len(data) > MANY_POINTS  # 点太多时画小一点，也不画误差线，否则看不清
    if not many:
        for i, (point, target) in enumerate(zip(data, fitted)):
            ax.plot(*np.array([target, point]).T, color="#666666", linewidth=1,
                    label="Residual" if i == 0 else None, zorder=2)
    ax.scatter(x, y, z, s=10 if many else 40, color="#257de0", edgecolor="white",
               linewidth=0.3 if many else 1, depthshade=False, label="Data", zorder=3)


def _finish(fig, ax, title, columns, path):
    ax.set_title(title)
    ax.set_xlabel(columns[0], labelpad=8)
    ax.set_ylabel(columns[1], labelpad=8)
    ax.set_zlabel(columns[2])
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def html_path(path):
    """网页和图片放在一起，只是后缀不同。"""
    return path.with_suffix(".html")


def _save_html(shape, data, fitted, title, columns, path, azimuth):
    """保存可转动的网页。plotly 的代码也写进文件里，没有网络也能打开。"""
    many = len(data) > MANY_POINTS
    traces = [shape]
    if not many:
        # None 把各条误差线隔开
        gaps = np.full(len(data), None)
        segments = [np.column_stack([fitted[:, i], data[:, i], gaps]).ravel() for i in range(3)]
        traces.append(go.Scatter3d(
            x=segments[0], y=segments[1], z=segments[2], mode="lines", name="Residual",
            line={"color": "#666666", "width": 3}, hoverinfo="skip",
        ))
    x, y, z = data.T
    hover = "<br>".join(f"{name}: %{{{axis}}}" for name, axis in zip(columns, "xyz"))
    traces.append(go.Scatter3d(
        x=x, y=y, z=z, mode="markers", name="Data",
        marker={"color": "#257de0", "size": 2.5 if many else 5},
        hovertemplate=hover + "<extra></extra>",
    ))
    angle = np.radians(azimuth)
    fig = go.Figure(traces)
    fig.update_layout(
        title={"text": title.replace("\n", "<br>"), "x": 0.5},
        template="plotly_white",
        font={"family": "Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"},
        scene={
            "xaxis_title": columns[0], "yaxis_title": columns[1], "zaxis_title": columns[2],
            "aspectmode": "cube",
            "camera": {"eye": {"x": 2.0 * np.cos(angle), "y": 2.0 * np.sin(angle), "z": 0.9},
                       "center": {"x": 0, "y": 0, "z": -0.15}},
        },
        legend={"x": 0, "y": 1},
        margin={"l": 0, "r": 0, "b": 0, "t": 80},
    )
    # 去掉工具栏里的“Share chart”，免得误点后把数据上传到 plotly 的网站
    fig.write_html(html_path(path), include_plotlyjs=True,
                   config={"displaylogo": False, "modeBarButtonsToRemove": ["sendChartToCloud"]})


def _new_axes():
    fig = plt.figure(figsize=(8, 6.5))
    return fig, fig.add_subplot(projection="3d", computed_zorder=False)


def save_surface_plot(data, predict, title, columns, path, label):
    """画出数据点和平面或曲面。predict 由每行一个 (x, y) 的数组算出 z。"""
    x, y, z = data.T
    grid_x, grid_y = np.meshgrid(np.linspace(x.min(), x.max(), 40),
                                 np.linspace(y.min(), y.max(), 40))
    grid_z = predict(np.column_stack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
    fitted = np.column_stack([x, y, predict(data[:, :2])])

    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = _new_axes()
        ax.plot_surface(grid_x, grid_y, grid_z, color="#f47230", alpha=0.35, shade=False,
                        linewidth=0, antialiased=False, label=label, zorder=1)
        # 稀疏的网格线让曲面的起伏更清楚
        ax.plot_wireframe(grid_x, grid_y, grid_z, rcount=9, ccount=9,
                          color="#f47230", linewidth=0.7, alpha=0.8, zorder=1.5)
        _draw_points(ax, data, fitted)
        # 从朝下倾斜的一侧看过去，避免平面看起来像一条线
        view_x, view_y = np.where(fit_linear(data[:, :2], z).slopes > 0, -1, 1)
        azimuth = np.degrees(np.arctan2(view_y, view_x))
        ax.view_init(elev=22, azim=azimuth)
        _finish(fig, ax, title, columns, path)

    shape = go.Surface(
        x=grid_x, y=grid_y, z=grid_z, name=label, showlegend=True, showscale=False,
        colorscale=[[0, "#f47230"], [1, "#f47230"]], opacity=0.6,
        hovertemplate="x: %{x:.4g}<br>y: %{y:.4g}<br>z: %{z:.4g}<extra></extra>",
    )
    _save_html(shape, data, fitted, title, columns, path, azimuth)


def save_line_plot(data, predict, title, columns, path):
    """画出数据点和空间直线。predict 由 x 算出直线上的 (x, y, z)。"""
    x = data[:, 0]
    ends = predict(np.array([x.min(), x.max()]))
    label = "Least-squares line"
    with plt.rc_context({"font.family": plot_fonts()}):
        fig, ax = _new_axes()
        ax.plot(*ends.T, color="#f47230", linewidth=2.5, label=label, zorder=2.5)
        _draw_points(ax, data, predict(x))
        ax.view_init(elev=22, azim=-60)
        _finish(fig, ax, title, columns, path)

    shape = go.Scatter3d(
        x=ends[:, 0], y=ends[:, 1], z=ends[:, 2], mode="lines", name=label,
        line={"color": "#f47230", "width": 8}, hoverinfo="skip",
    )
    _save_html(shape, data, predict(x), title, columns, path, azimuth=-60)

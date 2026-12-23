"""从 Excel 读取二维数据，用最小二乘法拟合直线 y = a*x + b。

用法：
    python fit_line.py examples/line_2d.xlsx
    python fit_line.py 数据.xlsx --x 温度 --y 长度 --sheet Sheet1
"""

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd


class LineFit(NamedTuple):
    slope: float
    intercept: float
    r_squared: float


def read_xy(path, x_col=None, y_col=None, sheet=0):
    """读取 Excel 的两列数据，返回 (x, y, x 列名, y 列名, 跳过的行数)。

    第一行是列名。不指定列时，用前两列。有空格子或非数字的行会被跳过。
    """
    table = pd.read_excel(path, sheet_name=sheet)
    if x_col is None or y_col is None:
        if table.shape[1] < 2:
            raise ValueError("表格至少需要两列数据")
        x_col = table.columns[0] if x_col is None else x_col
        y_col = table.columns[1] if y_col is None else y_col
    for col in (x_col, y_col):
        if col not in table.columns:
            names = "、".join(map(str, table.columns))
            raise ValueError(f"找不到列“{col}”，表格里有：{names}")

    x = pd.to_numeric(table[x_col], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(table[y_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    return x[valid], y[valid], str(x_col), str(y_col), int((~valid).sum())


def fit_line(x, y):
    """求使误差平方和 sum((y - (a*x + b))**2) 最小的 a 和 b。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x 和 y 的数据个数必须相同")
    if len(x) < 2:
        raise ValueError("至少需要两个有效的数据点")
    if np.all(x == x[0]):
        raise ValueError("所有 x 都相同，无法拟合 y = a*x + b")

    dx = x - x.mean()
    dy = y - y.mean()
    slope = np.sum(dx * dy) / np.sum(dx**2)
    intercept = y.mean() - slope * x.mean()

    residual = np.sum((y - (slope * x + intercept)) ** 2)
    total = np.sum(dy**2)
    # y 全部相同时 R² 没有定义
    r_squared = 1 - residual / total if total > 0 else float("nan")
    return LineFit(float(slope), float(intercept), float(r_squared))


def format_equation(fit):
    sign = "-" if fit.intercept < 0 else "+"
    return f"y = {fit.slope:.4g}x {sign} {abs(fit.intercept):.4g}"


def save_plot(x, y, fit, x_name, y_name, path):
    """把数据点和拟合直线画成 PNG。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 选用电脑上已有的中文字体，让中文列名能正常显示
    installed = {font.name for font in font_manager.fontManager.ttflist}
    chinese = ["Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB",
               "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
    fonts = ["DejaVu Sans"] + [name for name in chinese if name in installed]

    with plt.rc_context({"font.family": fonts}):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        ends = np.array([x.min(), x.max()])
        ax.plot(ends, fit.slope * ends + fit.intercept, color="#f47230",
                linewidth=2, label="Least-squares line")
        ax.scatter(x, y, s=64, color="#257de0", edgecolor="white",
                   linewidth=1.5, zorder=3, label="Data")
        ax.set_title(f"{format_equation(fit)}    R² = {fit.r_squared:.4f}", loc="left")
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)
        ax.grid(color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 Excel 读取数据并用最小二乘法拟合直线")
    parser.add_argument("excel", type=Path, help="Excel 文件（.xlsx）")
    parser.add_argument("--x", help="x 的列名，默认第一列")
    parser.add_argument("--y", help="y 的列名，默认第二列")
    parser.add_argument("--sheet", default=0, help="工作表名称，默认第一个")
    parser.add_argument("--output", type=Path, help="图片路径，默认是 <Excel 文件名>_fit.png")
    args = parser.parse_args(argv)

    try:
        x, y, x_name, y_name, skipped = read_xy(args.excel, args.x, args.y, args.sheet)
        fit = fit_line(x, y)
    except (OSError, ValueError) as error:
        sys.exit(f"错误：{error}")

    output = args.output or args.excel.with_name(f"{args.excel.stem}_fit.png")
    save_plot(x, y, fit, x_name, y_name, output)

    print(f"数据点：{len(x)} 个" + (f"（跳过 {skipped} 行无效数据）" if skipped else ""))
    print(f"直线：  {format_equation(fit)}")
    print(f"R²：    {fit.r_squared:.4f}")
    print(f"图片：  {output}")


if __name__ == "__main__":
    main()

"""直线、平面和曲线拟合共用的部分：读取 Excel、最小二乘计算、打印结果。"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

CONFIDENCE = 0.95


def t_value(dof):
    """把标准误差换算成 95% 置信区间半宽的倍数（t 分布）。"""
    return float(stats.t.ppf((1 + CONFIDENCE) / 2, dof)) if dof > 0 else float("nan")


class LinearFit(NamedTuple):
    """y = slopes[0]*x1 + slopes[1]*x2 + ... + intercept 的拟合结果。"""

    slopes: np.ndarray
    intercept: float
    slope_errors: np.ndarray  # 各斜率的标准误差
    intercept_error: float  # 截距的标准误差
    residual_std: float  # 残差标准差 s
    r_squared: float
    dof: int  # 自由度 = 数据点数 - 参数个数
    x_mean: np.ndarray
    slope_cov: np.ndarray  # 斜率的协方差矩阵

    @property
    def t_value(self):
        return t_value(self.dof)

    @property
    def params(self):
        return np.array([*self.slopes, self.intercept])

    @property
    def errors(self):
        return np.array([*self.slope_errors, self.intercept_error])

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.slopes + self.intercept

    def mean_error(self, x):
        """拟合值在 x 处的标准误差，用来画置信带。"""
        d = np.asarray(x, dtype=float) - self.x_mean
        n = self.dof + len(self.slopes) + 1
        return np.sqrt(self.residual_std**2 / n + np.sum((d @ self.slope_cov) * d, axis=1))


def read_columns(path, names, sheet=0):
    """读取 Excel 的几列数据，返回 (每行一个数据点的数组, 列名, 跳过的行数)。

    第一行是列名。names 里的 None 表示用表格中相同位置的列。
    有空格子或非数字的行会被跳过。
    """
    table = pd.read_excel(path, sheet_name=sheet)
    if table.shape[1] < len(names):
        raise ValueError(f"表格至少需要 {len(names)} 列数据")
    columns = [table.columns[i] if name is None else name for i, name in enumerate(names)]
    for col in columns:
        if col not in table.columns:
            available = "、".join(map(str, table.columns))
            raise ValueError(f"找不到列“{col}”，表格里有：{available}")
    if len(set(columns)) < len(columns):
        raise ValueError("同一列被用了两次，请用参数指定不同的列")

    data = np.column_stack(
        [pd.to_numeric(table[col], errors="coerce").to_numpy(dtype=float) for col in columns]
    )
    valid = np.isfinite(data).all(axis=1)
    return data[valid], [str(col) for col in columns], int((~valid).sum())


def fit_linear(x, y):
    """求使误差平方和最小的斜率和截距，并估计它们的不确定度。

    x 每行一个数据点、每列一个自变量。不确定度假设误差只在 y 上，
    各点误差互相独立、大小相近，并且大致服从正态分布。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = x.shape
    if y.shape != (n,):
        raise ValueError("自变量和因变量的数据个数必须相同")
    if n < k + 1:
        raise ValueError(f"至少需要 {k + 1} 个有效的数据点")

    x_mean = x.mean(axis=0)
    dx = x - x_mean
    dy = y - y.mean()
    # 先把各列缩放到相近大小，避免单位差别太大影响计算精度
    scale = np.linalg.norm(dx, axis=0)
    if np.any(np.ptp(x, axis=0) == 0) or np.linalg.matrix_rank(dx / scale) < k:
        if k == 1:
            raise ValueError("所有 x 都相同，无法拟合直线")
        if k == 2:
            raise ValueError("数据点的 x、y 都在同一条直线上，无法确定平面")
        raise ValueError("这些数据无法确定全部参数，请降低次数")
    inverse = np.linalg.pinv(dx / scale) / scale[:, None]
    slopes = inverse @ dy
    intercept = y.mean() - x_mean @ slopes

    residual = np.sum((dy - dx @ slopes) ** 2)
    total = np.sum(dy**2)
    dof = n - k - 1
    # 点数刚好等于参数个数时，没有多余的数据来估计误差
    variance = residual / dof if dof > 0 else float("nan")
    slope_cov = variance * (inverse @ inverse.T)
    return LinearFit(
        slopes=slopes,
        intercept=float(intercept),
        slope_errors=np.sqrt(np.diag(slope_cov)),
        intercept_error=float(np.sqrt(variance / n + x_mean @ slope_cov @ x_mean)),
        residual_std=float(np.sqrt(variance)),
        # 因变量全部相同时 R² 没有定义
        r_squared=float(1 - residual / total) if total > 0 else float("nan"),
        dof=dof,
        x_mean=x_mean,
        slope_cov=slope_cov,
    )


def signed(value):
    """写成方程中间的一项，比如 "+ 3" 或 "- 3"。"""
    return f"{'-' if value < 0 else '+'} {abs(value):.4g}"


def format_equation(fit, result, variables):
    text = f"{result} = {fit.slopes[0]:.4g}{variables[0]}"
    for slope, name in zip(fit.slopes[1:], variables[1:]):
        text += f" {signed(slope)}{name}"
    return f"{text} {signed(fit.intercept)}"


def _print_safely(text):
    """中文 Windows 把输出存成文件时用 GBK 编码，写不出“²”这类上标，改写成 ^2。"""
    encoding = sys.stdout.encoding or "utf-8"
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        for digit, superscript in enumerate("²³⁴⁵⁶", start=2):
            text = text.replace(superscript, f"^{digit}")
        text = text.encode(encoding, errors="replace").decode(encoding)
    print(text)


def print_count(fit, skipped):
    count = fit.dof + len(fit.params)
    _print_safely(f"数据点：{count} 个" + (f"（跳过 {skipped} 行无效数据）" if skipped else ""))


def print_fit(fit, equation, names="abcdefg"):
    """打印方程、各参数的不确定度和 R²。"""
    _print_safely(f"方程：  {equation}")
    for name, value, error in zip(names, fit.params, fit.errors):
        if fit.dof > 0:
            half = fit.t_value * error
            _print_safely(f"  {name} = {value:.4g} ± {error:.2g}"
                          f"    95% 置信区间 [{value - half:.4g}, {value + half:.4g}]")
        else:
            _print_safely(f"  {name} = {value:.4g}")
    if fit.dof > 0:
        _print_safely("  （± 后面是标准误差）")
        _print_safely(f"残差标准差：{fit.residual_std:.4g}")
    else:
        _print_safely("  数据点太少，无法估计不确定度")
    _print_safely(f"R²：    {fit.r_squared:.4f}")


def print_image(output):
    _print_safely(f"图片：  {output}")


def print_page(path):
    _print_safely(f"网页：  {path}（双击打开，左边看数字，右边看图）")


def print_report(fit, equation, skipped, output, names="abcdefg"):
    print_count(fit, skipped)
    print_fit(fit, equation, names)
    print_image(output)


def plot_fonts():
    """选用电脑上已有的中文字体，让中文列名能正常显示。"""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    chinese = ["Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB",
               "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
    return ["DejaVu Sans"] + [name for name in chinese if name in installed]


def add_common_arguments(parser):
    parser.add_argument("excel", type=Path, help="Excel 文件（.xlsx）")
    parser.add_argument("--sheet", default=0, help="工作表名称，默认第一个")
    parser.add_argument("--output", type=Path, help="图片路径，默认是 <Excel 文件名>_fit.png")


def fit_last_column(data):
    """最后一列是因变量，前面各列是自变量。"""
    return fit_linear(data[:, :-1], data[:, -1])


def source_name(args):
    """网页标题：文件名，指定了工作表时加上工作表名。"""
    return args.excel.name + (f" · {args.sheet}" if args.sheet else "")


def load_and_fit(args, names, fit_function=fit_last_column):
    """读取数据并拟合。出错时打印原因并退出。"""
    try:
        data, columns, skipped = read_columns(args.excel, names, args.sheet)
        fit = fit_function(data)
    except (OSError, ValueError) as error:
        sys.exit(f"错误：{error}")
    output = args.output or args.excel.with_name(f"{args.excel.stem}_fit.png")
    return data, columns, skipped, fit, output

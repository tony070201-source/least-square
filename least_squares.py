"""各个程序共用的部分：读取 Excel、命令行参数、打印结果。"""

import functools
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from equations import signed
from fitting import EQUAL, ROBUST, Weighting


@dataclass(frozen=True)
class Data:
    values: np.ndarray  # 每行一个数据点
    columns: list
    skipped: int
    y_errors: np.ndarray | None = None  # 因变量的测量误差
    y_errors_name: str = ""
    x_errors: np.ndarray | None = None
    x_errors_name: str = ""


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
    for col, values in zip(columns, data.T):
        if not np.isfinite(values).any():
            raise ValueError(f"列“{col}”里没有数字")
    valid = np.isfinite(data).all(axis=1)
    return data[valid], [str(col) for col in columns], int((~valid).sum())


def friendly_errors(main):
    """数据或文件有问题时，打印一句能看懂的话，而不是一长串报错。"""
    @functools.wraps(main)
    def wrapper(argv=None):
        try:
            main(argv)
        except (OSError, ValueError) as error:
            sys.exit(f"错误：{error}")
    return wrapper


def add_common_arguments(parser, columns):
    """columns 是 (参数名, 说明) 的列表，比如 ("x", "默认第一列")。"""
    parser.add_argument("excel", type=Path, help="Excel 文件（.xlsx）")
    for name, note in columns:
        parser.add_argument(f"--{name}", help=f"{name} 的列名，{note}")
    parser.add_argument("--sheet", default=0, help="工作表名称，默认第一个")
    parser.add_argument("--output", type=Path, help="图片路径，默认是 <Excel 文件名>_fit.png")


def add_weight_arguments(parser, target="y", robust=True, half_life=False,
                         x_errors=False):
    if x_errors:
        parser.add_argument("--xerr", metavar="列名",
                            help="x 的测量误差（±）在哪一列，要和 --yerr 一起用")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--yerr", metavar="列名",
                       help=f"{target} 的测量误差（±）在哪一列，误差小的点占的比重更大")
    if robust:
        group.add_argument("--robust", action="store_true",
                           help="稳健拟合：自动降低离谱的点的影响")
    if half_life:
        group.add_argument("--half-life", type=float, metavar="数值",
                           help="时间衰减加权：x 每往前这么多，权重减半，越新的数据越重要")


def load_data(args, names):
    yerr, xerr = getattr(args, "yerr", None), getattr(args, "xerr", None)
    if xerr and not yerr:
        raise ValueError("--xerr 要和 --yerr 一起用")
    extra = [name for name in (yerr, xerr) if name]
    values, columns, skipped = read_columns(args.excel, [*names, *extra], args.sheet)
    count = len(names)
    errors = [item for i, name in enumerate(columns[count:], start=count)
              for item in (values[:, i], name)]
    return Data(values[:, :count], columns[:count], skipped, *errors)


def choose_weighting(args, data):
    if data.y_errors is not None:
        return Weighting.from_errors(data.y_errors, data.x_errors)
    if getattr(args, "robust", False):
        return ROBUST
    if getattr(args, "half_life", None) is not None:
        return Weighting.from_half_life(data.values[:, 0], args.half_life)
    return EQUAL


def output_path(args):
    return args.output or args.excel.with_name(f"{args.excel.stem}_fit.png")


def source_name(args):
    """网页标题：文件名，指定了工作表时加上工作表名。"""
    return args.excel.name + (f" · {args.sheet}" if args.sheet else "")


def format_equation(fit, result, variables):
    text = f"{result} = {fit.slopes[0]:.4g}{variables[0]}"
    for slope, name in zip(fit.slopes[1:], variables[1:]):
        text += f" {signed(slope)}{name}"
    return f"{text} {signed(fit.intercept)}"


def format_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def say(text):
    """中文 Windows 把输出存成文件时用 GBK 编码，写不出“²”这类上标，改写成 ^2。"""
    encoding = sys.stdout.encoding or "utf-8"
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        for digit, superscript in enumerate("²³⁴⁵⁶", start=2):
            text = text.replace(superscript, f"^{digit}")
        text = text.encode(encoding, errors="replace").decode(encoding)
    print(text)


def print_section(section):
    """打印方程、各参数的不确定度、R² 和残差检查。"""
    fit = section.fit
    say(f"方程：  {section.equation}")
    for i, name in enumerate(section.names[:len(fit.params)]):
        value, error = fit.params[i], fit.errors[i]
        if not fit.has_errors:
            say(f"  {name} = {value:.4g}")
            continue
        half = fit.quantile * error
        extra = f"    {section.extra[0]} = {section.extra[1][i]}" if section.extra else ""
        line = (f"  {name} = {value:.4g} ± {error:.2g}"
                f"    95% 置信区间 [{value - half:.4g}, {value + half:.4g}]")
        say(line + (f"    p {_p_text(fit.p_values[i])}" if section.show_p else "") + extra)
    if fit.has_errors:
        say("  （± 后面是标准误差）")
    else:
        say("  数据点太少，无法估计不确定度")
    for name, value, error in section.derived:
        say(f"  {name} = {value:.4g} ± {error:.2g}")
    for name, value in section.statistics:
        say(f"{name}：{value}")
    for check in section.checks:
        say(f"{'! ' if check.ok is False else '  '}{check.title}：{check.text}")


def _p_text(p):
    text = format_p(p)
    return text if text.startswith("<") else f"= {text}"


def print_report(data, sections, output, page):
    count = len(data.values)
    say(f"数据点：{count} 个" + (f"（跳过 {data.skipped} 行无效数据）" if data.skipped else ""))
    for section in sections:
        print_section(section)
    say(f"图片：  {output}")
    say(f"网页：  {page}（双击打开，左边看数字，右边看图）")


def plot_fonts():
    """选用电脑上已有的中文字体，让中文列名能正常显示。"""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    chinese = ["Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB",
               "Noto Sans CJK SC", "WenQuanYi Zen Hei"]
    return ["DejaVu Sans"] + [name for name in chinese if name in installed]

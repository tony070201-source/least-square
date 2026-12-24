"""由拟合结果整理出要显示的内容，再保存网页、图片并打印。"""

import numpy as np

from diagnostics import check_residuals
from least_squares import print_report, say, source_name
from plot_2d import residual_path, save_residual_plots
from report import Section, report_path, save_report

WEIGHTING_NAMES = {
    "equal": "",
    "errors": "按测量误差加权",
    "orthogonal": "正交距离回归（x 和 y 都有误差）",
    "decay": "按时间衰减加权",
    "robust": "稳健拟合（Huber）",
}


def make_section(equation, names, fit, target, fitted, order=None, derived=(), show_p=False,
                 statistics=(), extra=(), checks=()):
    """order 是残差按什么排序，二维拟合用 x，默认用拟合值。"""
    basic = [("R²", f"{fit.r_squared:.4f}")]
    if np.isfinite(fit.residual_std):
        basic.append(("残差标准差", f"{fit.residual_std:.4g}"))
    if fit.weighting == "errors" and fit.dof > 0:
        basic.append(("χ²/自由度", f"{fit.chi2_reduced:.3g}"))
    method = WEIGHTING_NAMES["orthogonal" if fit.orthogonal else fit.weighting]
    if method:
        basic.append(("方法", method))
    return Section(
        equation=equation, names=list(names), fit=fit, target=target, fitted=fitted,
        statistics=[*basic, *statistics], extra=extra, derived=list(derived), show_p=show_p,
        checks=[*check_residuals(fit, fitted if order is None else order, fitted), *checks],
    )


def finish(args, output, data, sections, charts, order=None, order_name="", extra_html=""):
    """画残差图，保存网页并打印结果。"""
    charts = [*charts, *save_residual_plots(sections, order, order_name, output)]
    save_report(output, source_name(args), charts, data, sections, extra_html)
    print_report(data, sections, output, report_path(output))
    say(f"残差图：{residual_path(output)}")

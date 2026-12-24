"""把方程写成文字时用到的小函数。"""


def signed(value):
    """写成方程中间的一项，比如 "+ 3" 或 "- 3"。"""
    return f"{'-' if value < 0 else '+'} {abs(value):.4g}"


def format_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def p_text(p):
    """写成 "p = 0.012" 或 "p < 0.001"。"""
    text = format_p(p)
    return f"p {text}" if text.startswith("<") else f"p = {text}"

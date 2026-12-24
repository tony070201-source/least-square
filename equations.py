"""把方程写成文字时用到的小函数。"""


def signed(value):
    """写成方程中间的一项，比如 "+ 3" 或 "- 3"。"""
    return f"{'-' if value < 0 else '+'} {abs(value):.4g}"

"""自己输入公式的拟合，比如 "a*exp(-b*x) + c"。

公式先拆成一棵语法树，再逐个节点计算，只认识下面列出的运算和函数，不会执行其他代码。
"""

import ast
import itertools
import re

import numpy as np

from fitting import EQUAL, fit_general, solve_nonlinear

FUNCTIONS = {
    "exp": np.exp, "ln": np.log, "log": np.log, "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    # 求导时会代入复数，所以不能直接用 np.abs
    "abs": lambda value: np.where(np.real(value) < 0, -value, value),
}
CONSTANTS = {"pi": np.pi, "e": np.e}
OPERATORS = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
    ast.Pow: np.power,
}
MAX_PARAMS = 8
MAX_LENGTH = 300
SYMBOLS = str.maketrans({"（": "(", "）": ")", "，": ",", "×": "*", "·": "*", "÷": "/",
                         "−": "-", "＋": "+", "－": "-", "＊": "*", "／": "/", "＝": "=",
                         "π": "pi", "²": "^2", "³": "^3", "⁴": "^4"})


class Formula:
    def __init__(self, text):
        text = text.translate(SYMBOLS).strip()
        if len(text) > MAX_LENGTH:
            raise ValueError(f"公式太长，最多 {MAX_LENGTH} 个字符")
        text = re.sub(r"^y\s*=\s*", "", text)
        try:
            self.tree = ast.parse(text.replace("^", "**"), mode="eval").body
        except (SyntaxError, RecursionError, MemoryError):
            raise ValueError(f"看不懂公式“{text}”。乘号要写出来，比如 2*x；"
                             "乘方写成 x^2") from None
        self.names = []
        self.uses_x = False
        self._check(self.tree)
        if not self.uses_x:
            raise ValueError("公式里要有 x")
        if not self.names:
            raise ValueError("公式里要有待定的参数，比如 a、b")
        if len(self.names) > MAX_PARAMS:
            raise ValueError(f"参数太多，最多 {MAX_PARAMS} 个")

    def _check(self, node):
        """只允许认识的写法，同时按出现的顺序记下参数的名字。"""
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            self._check(node.left)
            self._check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            self._check(node.operand)
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            pass
        elif isinstance(node, ast.Name):
            if node.id == "x":
                self.uses_x = True
            elif node.id in FUNCTIONS:
                raise ValueError(f"{node.id} 后面要有括号，比如 {node.id}(x)")
            elif node.id not in CONSTANTS and node.id not in self.names:
                self.names.append(node.id)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", None)
            if name not in FUNCTIONS:
                raise ValueError(f"不认识的函数“{ast.unparse(node.func)}”。可以用："
                                 f"{'、'.join(FUNCTIONS)}。如果是相乘，请写出乘号，比如 a*(x+1)")
            if len(node.args) != 1 or node.keywords:
                raise ValueError(f"{name} 的括号里只能有一个值")
            self._check(node.args[0])
        else:
            raise ValueError(f"公式里不能用“{ast.unparse(node)}”")

    def evaluate(self, x, params):
        values = {"x": np.ravel(x) * 1.0, **CONSTANTS, **dict(zip(self.names, params))}

        def compute(node):
            if isinstance(node, ast.BinOp):
                return OPERATORS[type(node.op)](compute(node.left), compute(node.right))
            if isinstance(node, ast.UnaryOp):
                value = compute(node.operand)
                return -value if isinstance(node.op, ast.USub) else value
            if isinstance(node, ast.Constant):
                return np.float64(node.value)
            if isinstance(node, ast.Name):
                return values[node.id]
            return FUNCTIONS[node.func.id](compute(node.args[0]))

        with np.errstate(all="ignore"):
            return compute(self.tree) * np.ones(len(values["x"]))

    def jacobian(self, x, params):
        columns = []
        for i in range(len(params)):
            shifted = np.array(params, dtype=complex)
            shifted[i] += 1e-30j  # 复数步长求导，没有相减的误差
            columns.append(self.evaluate(x, shifted).imag / 1e-30)
        return np.column_stack(columns)

    def format(self, params):
        """把参数换成数值，写成方程。"""
        numbers = {name: float(f"{value:.4g}") for name, value in zip(self.names, params)}

        class Fill(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id not in numbers:
                    return node
                size = abs(numbers[node.id])
                number = ast.Constant(int(size) if size == int(size) and size < 1e6 else size)
                return ast.UnaryOp(ast.USub(), number) if numbers[node.id] < 0 else number

        filled = Fill().visit(ast.parse(ast.unparse(self.tree), mode="eval").body)
        text = ast.unparse(filled).replace(" ** ", "^")
        return "y = " + text.replace("+ -", "- ").replace("- -", "+ ")


def parse_start(text, names):
    """把 "a=1, b=0.5" 变成每个参数的起点。"""
    values = {}
    for part in text.replace("，", ",").split(","):
        name, _, value = (item.strip() for item in part.partition("="))
        try:
            values[name] = float(value)
        except ValueError:
            raise ValueError(f"看不懂起点“{part.strip()}”，请写成 a=1,b=0.5 的样子") from None
    if set(values) != set(names):
        raise ValueError(f"起点要包括公式里的全部参数：{'、'.join(names)}")
    return np.array([values[name] for name in names])


def fit_formula(x, y, formula, weighting=EQUAL, start=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    count = len(formula.names)
    if len(np.unique(x)) < count:
        raise ValueError(f"至少需要 {count} 个 x 不同的有效数据点")
    linear = _linear_params(formula, x)

    def solve(weights, previous):
        if previous is not None:
            starts = [previous]
        elif start is not None:
            starts = [start]
        else:
            starts = _find_starts(formula, linear, x, y, weights)
        if not starts:
            raise ValueError("找不到能计算的起点：公式在这些 x 上可能没有意义，比如对负数开方或取对数。"
                             "也可以用 --start 指定起点")
        return _prefer_positive(formula, x, solve_nonlinear(
            formula.evaluate, formula.jacobian, x, y, weights, starts))

    fit = fit_general(
        solve, formula.evaluate, formula.jacobian, lambda inner: (inner, np.eye(count)),
        x, y, weighting,
        "这些数据无法确定公式里的全部参数。可能有的参数可以互相代替，比如 a*b*x 里的 a 和 b",
    )
    if not np.all(np.isfinite(fit.predict(x))):
        raise ValueError("公式在有的数据点上算不出数值")
    return fit


def _prefer_positive(formula, x, params):
    """公式里的 c^2 分不清 c 的正负。改变符号后曲线不变时，选负数最少的一组。"""
    fitted = formula.evaluate(x, params)
    size = np.max(np.abs(fitted))
    best = params
    for signs in itertools.product([1, -1], repeat=len(params)):
        trial = params * signs
        if np.sum(trial < 0) < np.sum(best < 0) and np.allclose(
                formula.evaluate(x, trial), fitted, rtol=0, atol=1e-9 * size):
            best = trial
    return best


@np.errstate(all="ignore")
def _linear_params(formula, x):
    """找出可以直接求解的参数：把它们一起改变时，导数不变。"""
    rng = np.random.default_rng(0)
    count = len(formula.names)
    chosen = []
    for i in range(count):
        trial = [*chosen, i]
        tests = []
        for _ in range(3):
            first = rng.uniform(0.2, 2, count)
            second = first.copy()
            second[trial] = rng.uniform(0.2, 2, len(trial))
            before = formula.jacobian(x, first)[:, trial]
            after = formula.jacobian(x, second)[:, trial]
            usable = np.isfinite(before) & np.isfinite(after)
            tests.append(usable.any() and np.allclose(before[usable], after[usable], rtol=1e-9))
        if all(tests):
            chosen = trial
    return chosen


@np.errstate(all="ignore")
def _find_starts(formula, linear, x, y, weights):
    """随机试很多组参数，能直接求解的参数就直接求解，留下误差最小的几组。"""
    count = len(formula.names)
    others = [i for i in range(count) if i not in linear]
    rng = np.random.default_rng(0)
    root = np.sqrt(weights)
    span = np.ptp(x) or 1.0
    at = np.unique(x)
    between = np.interp(np.linspace(0, len(at) - 1, 8 * len(at)), np.arange(len(at)), at)

    def wiggle(params, values):
        return np.sum(np.abs(np.diff(formula.evaluate(values, params))))

    found = []
    for _ in range(min(4000, 1000 * len(others)) if others else 1):
        params = np.zeros(count)
        for i in others:
            # 参数可能是变化的快慢、x 的位置、y 的大小，或者一个普通的数
            kind = rng.integers(4)
            size = 10 ** rng.uniform(-1.5, 1.7)
            params[i] = [size / span, rng.uniform(x.min(), x.max()), size * np.abs(y).max(),
                         size / 5][kind]
            if kind != 1 and rng.random() < 0.4:
                params[i] *= -1
        if linear:
            base = formula.evaluate(x, params)
            matrix = formula.jacobian(x, params)[:, linear] * root[:, None]
            size = np.linalg.norm(matrix, axis=0)
            if not np.all(np.isfinite(base)) or not np.all(np.isfinite(size)) or np.any(size == 0):
                continue
            params[linear] = np.linalg.lstsq(matrix / size, (y - base) * root)[0] / size
        # 在数据点之间来回摆动的曲线只是碰巧经过数据点
        if wiggle(params, between) > 3 * wiggle(params, at):
            continue
        error = np.sum(((formula.evaluate(x, params) - y) * root) ** 2)
        if np.isfinite(error):
            found.append((error, params))
    found.sort(key=lambda item: item[0])
    return [params for _, params in found[:12]]

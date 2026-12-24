# least-square

从 Excel 读取数据，用最小二乘法（least squares）做拟合，也可以拟合概率分布。

## 安装

```
pip install -r requirements.txt
```

## 使用

| | 二维（两列数据） | 三维（三列数据） |
|---|---|---|
| **直线** | `fit_line.py` | `fit_line_3d.py` |
| **平面** | | `fit_plane.py` |
| **曲线 / 曲面** | `fit_curve.py` | `fit_surface.py` |
| **不知道选哪种** | `compare_models.py` | |

自变量更多时用 `fit_multi.py`（多元线性回归）。想知道数据服从哪种概率分布时，用 `fit_distribution.py`（一列数据）或 `fit_bivariate_normal.py`（两列数据），见“概率分布”一节。

拿到一份二维数据，不确定该用哪种曲线时，先让程序自动比较：

```
python compare_models.py examples/compare.xlsx
```

它会把下面这些曲线都试一遍，排出名次，推荐一种并说明理由。

二维数据拟合直线 y = ax + b：

```
python fit_line.py examples/line_2d.xlsx
```

三维数据拟合平面 z = ax + by + c：

```
python fit_plane.py examples/plane_3d.xlsx
```

二维数据拟合曲线，用 `--model` 选择类型：

```
python fit_curve.py examples/curve_poly.xlsx --model poly --degree 2
python fit_curve.py examples/curve_exp.xlsx --model exp
```

| `--model` | 曲线 | 说明 |
|---|---|---|
| `poly` | 多项式 y = axⁿ + bxⁿ⁻¹ + … | `--degree` 指定次数 n，1 到 6，默认 2 |
| `exp` | 指数 y = a·e^(bx) | |
| `expc` | 带常数项的指数 y = a·e^(bx) + c | 先快后慢，最后稳定在 c，比如冷却、充电 |
| `power` | 幂函数 y = a·x^b | 要求 x > 0 |
| `log` | 对数 y = a·ln(x) + b | 要求 x > 0 |
| `sin` | 正弦 y = a·sin(bx + c) + d | 周期变化，比如振动、四季气温 |
| `gauss` | 高斯峰 y = a·e^(−(x−b)²/(2c²)) + d | 有一个峰，比如光谱 |
| `logistic` | S 形 y = a / (1 + e^(−b(x−c))) | 先慢后快再饱和，比如人口、细菌 |

后三种的例子在 `examples/curve_shapes.xlsx` 里：

```
python fit_curve.py examples/curve_shapes.xlsx --sheet 正弦 --model sin
python fit_curve.py examples/curve_shapes.xlsx --sheet 高斯峰 --model gauss
python fit_curve.py examples/curve_shapes.xlsx --sheet S形 --model logistic
```

也可以自己输入公式，比如老师给的公式：

```
python fit_curve.py 数据.xlsx --formula "a*exp(-b*x) + c"
python fit_curve.py 数据.xlsx --formula "a*x/(b+x)" --start a=5,b=1
```

公式里 `x` 是自变量，其他字母都是要拟合的参数（`e` 和 `pi` 除外，它们是常数）。乘号要写出来，乘方写成 `x^2`，可以用 `exp`、`ln`、`log10`、`sqrt`、`sin`、`cos`、`tan`、`abs` 等函数，`log` 也表示自然对数。程序会自动寻找合适的起点；结果不理想时，用 `--start` 给每个参数一个大概的值。

多元线性回归 y = b₁x₁ + b₂x₂ + … + 截距，默认最后一列是 y，其他列都是 x：

```
python fit_multi.py examples/multi.xlsx
python fit_multi.py 数据.xlsx --y 房价 --x 面积 房龄 楼层
```

三维数据拟合空间直线 y = ax + b、z = cx + d：

```
python fit_line_3d.py examples/line_3d.xlsx
```

三维数据拟合多项式曲面，用 `--degree-x` 和 `--degree-y` 指定 x、y 的最高次数（1 到 4，默认 2）：

```
python fit_surface.py examples/surface_3d.xlsx
```

程序会打印方程、每个参数的不确定度和 R²，并在 Excel 文件旁边保存这些文件：

- **网页**（`.html`）：双击用浏览器打开，不需要网络。左边是方程、参数、不确定度、R² 和数据表，右边是可以交互的图。点一行数据，图上会标出对应的点；点图上的点，左边会找到对应的行。鼠标停在点上可以看数值，滚轮缩放，点图例可以隐藏或显示某一项。三维图按住左键拖动可以转动。
- **图片**（`.png`）：方便放进文档。`_residuals.png` 是残差图和正态 Q-Q 图。

Excel 第一行写列名，下面写数据。默认按顺序用前两列（x、y）或前三列（x、y、z），也可以自己指定：

```
python fit_line.py 数据.xlsx --x 温度 --y 长度 --sheet Sheet1
python fit_plane.py 数据.xlsx --x 温度 --y 压力 --z 体积
```

## 概率分布

一列数据，自动比较常见的分布并推荐一种：

```
python fit_distribution.py examples/distributions.xlsx --sheet 身高
python fit_distribution.py examples/distributions.xlsx --sheet 投篮 --trials 10
python fit_distribution.py 数据.xlsx --column 成绩 --dist normal --between 60 80
```

- `--dist` 指定一种分布，不再自动比较。
- `--trials` 是二项分布的试验次数 n，比如每次投 10 个球。只有 0 和 1 的数据会自动当作 n = 1。
- `--between` 计算数值落在一个范围内的概率。

| `--dist` | 分布 | 常见的例子 |
|---|---|---|
| `normal` | 正态分布 | 身高、测量误差、考试分数 |
| `lognormal` | 对数正态分布 | 收入、房价 |
| `exponential` | 指数分布 | 等待时间、放射性衰变（time decay） |
| `gamma` | 伽马分布 | 等待几件事发生的总时间、降水量 |
| `weibull` | 韦布尔分布 | 零件寿命、风速 |
| `uniform` | 均匀分布 | 一个范围内每个值可能性相同 |
| `t` | t 分布 | 比正态分布更容易出现极端值，比如股票收益 |
| `beta` | 贝塔分布 | 0 到 1 之间的比例 |
| `binomial` | 二项分布 | n 次试验里成功几次 |
| `poisson` | 泊松分布 | 一小时来几个电话 |
| `geometric` | 几何分布 | 第几次才成功 |
| `nbinom` | 负二项分布 | 比泊松分布更分散的次数 |
| `randint` | 离散均匀分布 | 掷骰子 |

两列互相关联的数据，拟合二元正态分布，得到平均值、标准差和相关系数 ρ，并画出椭圆和可以转动的三维密度图：

```
python fit_bivariate_normal.py examples/distributions.xlsx --sheet 身高体重
```

### 为什么不用最小二乘法

拟合分布时只有一列数据，没有“x 对应的 y”，所以用**最大似然法**（maximum likelihood）：找一组参数，让这份数据出现的可能性最大。

两种方法有联系：如果误差服从大小相同的正态分布，最大似然法得到的直线就是最小二乘直线。

正态分布的 σ 用的是最大似然估计，除以 n。描述统计里的标准差除以 n − 1，所以稍大一点。

### 怎样判断分布合不合适

- **AICc 排名**：和比较曲线时一样，拟合得越好越低，参数越多越高。
- **KS 检验**（连续分布）：比较数据和分布的累积比例。参数是从同一份数据估计的，直接查表会让 p 值偏大，所以程序用反复抽样来计算 p 值。
- **卡方检验**（离散分布）：比较每个取值的实际次数和期望次数，期望次数不到 5 的取值会合并。
- **Q-Q 图**：点越贴近直线越像。

p 值不小于 0.05 只表示看不出差别，不能证明数据就是这种分布。数据少时，几种分布常常都说得通。

## 让一些点更重要

默认所有点一样重要。下面几个选项每次用一种：

| 选项 | 什么时候用 | 做法 |
|---|---|---|
| `--yerr 列名` | 每个点有自己的测量误差（±） | 权重是 1/误差²，图上画出误差棒 |
| `--xerr 列名 --yerr 列名` | x 和 y 都有测量误差 | 正交距离回归。只用于 `fit_line.py` 和 `fit_curve.py` |
| `--robust` | 有几个明显离谱的点 | 自动降低离谱的点的权重（Huber 方法） |
| `--half-life 数值` | 越新的数据越重要（time decay） | x 每往前这么多，权重减半。只用于 `fit_line.py` 和 `fit_curve.py` |

```
python fit_line.py 数据.xlsx --yerr 误差
python fit_line.py examples/line_xy_errors.xlsx --xerr x误差 --yerr y误差
python fit_line.py examples/calgary_airport.xlsx --sheet 逐年气温 --half-life 20
```

三维数据的 `--yerr` 指因变量 z 的误差。空间直线有两个因变量，所以 `fit_line_3d.py` 只有 `--robust`。

## 例子

`examples/calgary_airport.xlsx` 是真实数据，见下面一节。`examples/` 里的其他文件是模拟数据：在下面这些方程上加了随机误差。

| 文件 | 方程 | 误差的标准差 |
|---|---|---|
| `line_2d.xlsx` | y = 2x + 1 | 1 |
| `plane_3d.xlsx` | z = 1.5x − 0.8y + 5 | 1 |
| `line_3d.xlsx` | y = 1.5x + 2，z = −0.8x + 10 | 1 |
| `surface_3d.xlsx` | z = 0.5x² − 0.4xy + 0.3y² + x + 2 | 1 |
| `curve_poly.xlsx` | y = 0.5x² − 3x + 4 | 1 |
| `curve_exp.xlsx` | y = 2·e^(0.3x) | 1 |
| `multi.xlsx` | 房价 = 3·面积 − 2·房龄 + 1.5·楼层 + 40 | 12 |
| `line_xy_errors.xlsx` | y = 1.8x + 3，x 和 y 都有误差 | 见表格 |
| `distributions.xlsx` | 各种概率分布，每个工作表一种 | |
| `compare.xlsx` | y = 70·e^(−x/14) + 22 | 1 |

## 真实数据：卡尔加里国际机场的气温和降水

```
python fit_line.py examples/calgary_airport.xlsx --sheet 逐年气温 --output line.png
python fit_line_3d.py examples/calgary_airport.xlsx --sheet 逐年高低温 --output line_3d.png
python fit_plane.py examples/calgary_airport.xlsx --sheet 夏季 --output plane.png
python fit_curve.py examples/calgary_airport.xlsx --sheet 月平均 --degree 4 --output curve.png
python fit_surface.py examples/calgary_airport.xlsx --sheet 逐月气温 --degree-x 4 --degree-y 1 --output surface.png
```

数据整理自 NOAA 的 [GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)，原始观测来自加拿大环境与气候变化部。机场在 2012 年换过气象站，数据做了校正，具体做法写在 Excel 的“说明”表里。

## 原理

找到一组参数，让所有点的误差平方和最小。直线的情况是让 Σ(y − (ax + b))² 最小：

- a = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²
- b = ȳ − a·x̄

平面是同样的道理，多一个自变量，用矩阵求解。

多项式和对数也能直接用矩阵求解。其他曲线不行，程序会先找一个合适的起点，再逐步逼近误差平方和最小的参数。

R² 越接近 1，拟合结果和数据越吻合。但多项式次数越高，R² 总会越大，不代表曲线更合理，所以尽量用能说明问题的最低次数。

## 怎样自动比较模型

只比 R² 不公平，参数多的模型总占便宜。`compare_models.py` 用的是 **AICc**：拟合得越好分数越低，参数越多分数越高，最后选分数低的。分数相差不到 2 的模型，数据分不出好坏，程序就推荐参数最少的那个。

表格里还有**交叉验证误差**：把数据分成几份，轮流留一份不参加拟合，再看预测得准不准。它从另一个角度检查模型有没有过度拟合。

排名第一只表示在这些模型里最合适，不表示它就是真正的规律。如果有理论公式，应该优先用理论公式。

## 残差检查

残差是实际值减拟合值。模型合适时，残差应该像随机的噪声。程序会自动检查四件事：

| 检查 | 方法 | 有问题时怎么办 |
|---|---|---|
| 残差有没有规律 | 游程检验 | 换一种曲线 |
| 误差大小是否一致 | 残差大小与拟合值的等级相关 | 用 `--yerr` 加权 |
| 误差是否服从正态分布 | Shapiro-Wilk 检验、Q-Q 图 | 点少时置信区间要小心使用 |
| 有没有离谱的点 | 标准化残差超过 3 | 检查原始记录，或用 `--robust` |

x 也有误差时，只看 y 方向的误差会让斜率偏小。正交距离回归同时考虑两个方向，让 Σ(Δx²/σx² + Δy²/σy²) 最小。

## 怎样看多元线性回归

- **每个系数**：其他自变量不变时，这个自变量每增加 1，y 平均变化多少。p 值小于 0.05，一般认为它确实有影响。
- **F 检验**：检验所有自变量合起来有没有用。
- **调整后的 R²**：考虑了自变量的个数，加入没用的自变量不会变大。
- **VIF**（方差膨胀因子）：自变量之间有多重复。超过 10 时，单个系数不可靠，可以去掉一个重复的自变量。

## 不确定度

输出里的 `a = 2.04 ± 0.062`，± 后面是标准误差。

- **残差标准差** s = √(误差平方和 / (n − 参数个数))，表示数据点一般偏离拟合结果多少。
- **标准误差**：参数估计值的不确定程度。直线斜率的标准误差是 s / √Σ(x − x̄)²。
- **95% 置信区间**：参数 ± t × 标准误差，t 来自自由度为 n − 参数个数 的 t 分布。
- 直线图和曲线图里的浅色带是拟合结果的 95% 置信带，不是单个数据点的范围。

多项式和对数以外的曲线，标准误差与置信区间是近似值，数据点越多、误差越小就越准。

这些结果假设误差只在因变量上，各点误差互相独立、大小相近（或者大小已由 `--yerr` 给出），并且大致服从正态分布。

## 计划

- [x] 第一步：二维数据拟合直线
- [x] 第二步：三维数据拟合平面，加上不确定度
- [x] 第三步：曲线拟合（多项式、指数、幂函数、对数）
- [x] 第四步：三维直线和三维曲面
- [x] 第五步：可以用鼠标转动的三维图
- [x] 第六步：左边数字、右边交互图的网页
- [x] 第七步：自动比较模型、残差检查、加权和稳健拟合，新增四种曲线
- [x] 第八步：x 和 y 都有误差的拟合、自己输入公式、多元线性回归
- [x] 第九步：概率分布

## 测试

```
python -m pytest
```

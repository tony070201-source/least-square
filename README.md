# least-square

从 Excel 读取数据，用最小二乘法（least squares）做拟合。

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
| `power` | 幂函数 y = a·x^b | 要求 x > 0 |
| `log` | 对数 y = a·ln(x) + b | 要求 x > 0 |

三维数据拟合空间直线 y = ax + b、z = cx + d：

```
python fit_line_3d.py examples/line_3d.xlsx
```

三维数据拟合多项式曲面，用 `--degree-x` 和 `--degree-y` 指定 x、y 的最高次数（1 到 4，默认 2）：

```
python fit_surface.py examples/surface_3d.xlsx
```

程序会打印方程、每个参数的不确定度和 R²，并在 Excel 文件旁边保存两个文件：

- **网页**（`.html`）：双击用浏览器打开，不需要网络。左边是方程、参数、不确定度、R² 和数据表，右边是可以交互的图。点一行数据，图上会标出对应的点；点图上的点，左边会找到对应的行。鼠标停在点上可以看数值，滚轮缩放，点图例可以隐藏或显示某一项。三维图按住左键拖动可以转动。
- **图片**（`.png`）：方便放进文档。

Excel 第一行写列名，下面写数据。默认按顺序用前两列（x、y）或前三列（x、y、z），也可以自己指定：

```
python fit_line.py 数据.xlsx --x 温度 --y 长度 --sheet Sheet1
python fit_plane.py 数据.xlsx --x 温度 --y 压力 --z 体积
```

`examples/calgary_airport.xlsx` 是真实数据，见下面一节。`examples/` 里的其他文件是模拟数据：在下面这些方程上加了随机误差。

| 文件 | 方程 | 误差的标准差 |
|---|---|---|
| `line_2d.xlsx` | y = 2x + 1 | 1 |
| `plane_3d.xlsx` | z = 1.5x − 0.8y + 5 | 1 |
| `line_3d.xlsx` | y = 1.5x + 2，z = −0.8x + 10 | 1 |
| `surface_3d.xlsx` | z = 0.5x² − 0.4xy + 0.3y² + x + 2 | 1 |
| `curve_poly.xlsx` | y = 0.5x² − 3x + 4 | 1 |
| `curve_exp.xlsx` | y = 2·e^(0.3x) | 1 |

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

多项式和对数也能直接用矩阵求解。指数和幂函数不行，程序会先找一个合适的起点，再逐步逼近误差平方和最小的参数。

R² 越接近 1，拟合结果和数据越吻合。但多项式次数越高，R² 总会越大，不代表曲线更合理，所以尽量用能说明问题的最低次数。

## 不确定度

输出里的 `a = 2.04 ± 0.062`，± 后面是标准误差。

- **残差标准差** s = √(误差平方和 / (n − 参数个数))，表示数据点一般偏离拟合结果多少。
- **标准误差**：参数估计值的不确定程度。直线斜率的标准误差是 s / √Σ(x − x̄)²。
- **95% 置信区间**：参数 ± t × 标准误差，t 来自自由度为 n − 参数个数 的 t 分布。
- 直线图和曲线图里的浅色带是拟合结果的 95% 置信带，不是单个数据点的范围。

指数和幂函数的标准误差与置信区间是近似值，数据点越多、误差越小就越准。

这些结果假设误差只在因变量上，各点误差互相独立、大小相近，并且大致服从正态分布。

## 计划

- [x] 第一步：二维数据拟合直线
- [x] 第二步：三维数据拟合平面，加上不确定度
- [x] 第三步：曲线拟合（多项式、指数、幂函数、对数）
- [x] 第四步：三维直线和三维曲面
- [x] 第五步：可以用鼠标转动的三维图
- [x] 第六步：左边数字、右边交互图的网页

## 测试

```
python -m pytest
```

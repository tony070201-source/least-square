# least-square

从 Excel 读取数据，用最小二乘法（least squares）做拟合。

## 安装

```
pip install -r requirements.txt
```

## 使用

```
python fit_line.py examples/line_2d.xlsx
```

程序会打印直线方程和 R²，并在 Excel 文件旁边保存一张图。

Excel 第一行写列名，下面写数据。默认第一列是 x，第二列是 y，也可以自己指定：

```
python fit_line.py 数据.xlsx --x 温度 --y 长度 --sheet Sheet1
```

`examples/line_2d.xlsx` 是模拟数据：在 y = 2x + 1 上加了随机误差。

## 原理

找到 a 和 b，让所有点的误差平方和 Σ(y − (ax + b))² 最小：

- a = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²
- b = ȳ − a·x̄

R² 越接近 1，直线和数据越吻合。

## 计划

- [x] 第一步：二维数据拟合直线
- [ ] 第二步：三维数据拟合平面 z = ax + by + c
- [ ] 第三步：曲线拟合（多项式、指数等）

## 测试

```
python -m pytest
```

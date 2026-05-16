import numpy as np
import matplotlib.pyplot as plt

from collections import OrderedDict


from common.optimizer import *

# 定义目标函数:f(x,y) = 1/20 * x^2 + y^w
def f(x, y):
    return x ** 2 / 20.0 + y ** 2

# 定义梯度计算方法，得到一个长度为2 的向量
def f_grad(x, y):
    return x / 10.0, 2.0 * y

# 定义初始点位置
init_pos = np.array([-7.0, 2.0])

# 定义参数和梯度
params = {}
grads = {}

# 定义优化器，指定学习率
optimizers = OrderedDict()
optimizers["SGD"] = SGD(lr=0.9) # 学习率 >> 取1容易发散
optimizers["Momentum"] = Momentum(lr=0.11, momentum=0.85) # 有冲量，速度会变快，学习率给小
optimizers["AdaGrad"] = AdaGrad(lr=1.5) # 学习率会衰减
optimizers["Adam"] = Adam(lr=0.5, beta1=0.5, beta2=0.999)

# 子图序号
idx = 1

# 遍历优化器，用优化器更新参数求解最小值点
for key in optimizers:
    optimizer = optimizers[key]
    # 记录参数点更新的历史
    x_history = []
    y_history = []
    # 参数初始化
    params["x"], params["y"] = init_pos[0], init_pos[1]
    # 指定迭代次数30次
    for i in range(30):
        # 记录参数点更新历史
        x_history.append(params["x"])
        y_history.append(params["y"])
        # 1.计算梯度
        grads["x"], grads["y"] = f_grad(params["x"], params["y"])
        # 2.参数更新
        optimizer.update(params, grads)

    # 绘制图像
    x = np.arange(-10, 10, 0.01)
    y = np.arange(-5, 5, 0.01)
    X,Y = np.meshgrid(x, y) # 生成网格点
    Z = f(X, Y)
    Z[Z>7] = 0  # Z高度大于7的部分不画
    # 定义子图
    plt.subplot(2,2,idx)
    idx += 1
    # 绘制等高线
    plt.contour(X, Y, Z)
    # 单独画出最小点
    plt.plot(0,0,'+')
    # 画出轨迹曲线
    plt.plot(x_history, y_history, 'o-', color="red",markersize=2,label=key)
    plt.xlim(-10,10)
    plt.ylim(-5,5)
    plt.legend(loc='best')
plt.show()

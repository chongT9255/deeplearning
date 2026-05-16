import numpy as np

# 数值微分的方式：使用导数的定义求导数和梯度
# 数值微分求导，x是一个标量
def numerical_diff(f, x):
    h = 1e-4 # 微小量  h
    # 使用中心差分的方式求解导数
    return (f(x + h) - f(x - h))/ (2 * h)

# 数值微分求梯度，传入x是一个向量
# 加 _ 说明这个函数是一个底层函数
def _numerical_gradient(f, x):
    h = 1e-4
    grad = np.zeros_like(x) # 求解的梯度向量的形状与x是一样的
    for idx in range(x.size):
        # 将x[idx]的值保存下来
        tmp_val = x[idx]
        # 加入微小量h
        x[idx] = tmp_val + h
        fxh1 = f(x)
        # 减去微小量h
        x[idx] = tmp_val - h
        fxh2 = f(x)
        # 利用中心差分公式计算偏导数
        grad[idx] = (fxh1 - fxh2) / (2 * h)
        # 恢复x[idx]的值
        x[idx] = tmp_val
    return grad

# 如果传入的X是一个矩阵，这时需要将上面的函数通用化
def numerical_gradient(f, X):
    if X.ndim == 1:
        return _numerical_gradient(f,X)
    else:
        grad = np.zeros_like(X) # 求解的梯度向量的形状与X是一样的
        # 遍历X中的每一行数据，分别求梯度
        for idx,x in enumerate(X):
            grad[idx] = _numerical_gradient(f,x)

        return grad

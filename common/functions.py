# functions.py
# description: 实现神经网络中相关的激活函数
# author: zct
import numpy as np

# 激活函数
# 阶跃函数
# 方式一：只能处理标量数据，对向量数据处理不了
def binary_step_base(x):
    if x >= 0:
        return 1
    else:
        return 0
# 方式二：引入numpy 模块，处理向量数据
def binary_step(x):
    # 输入向量处理
    # x>0 输出的是布尔值，加了dtype=int，转为整型
    return np.array(x > 0,dtype=int )

# Sigmoid函数
def sigmoid(x):
    return 1/(1 + np.exp(-x))


def Identity(x):
    return x

# ReLU函数
def relu(x):
    return np.maximum(0,x)

# Softmax函数
def softmax0(x):
    return np.exp(x)/np.sum(np.exp(x))

# 考虑输入的时矩阵的数据
def softmax(x):
    # 如果输入的时二维矩阵
    if np.ndim(x) == 2:
        # 矩阵形状 (N, D) = 样本数 N，类别数 D
        x = x.T # 转置 → (D, N)
        x = x - np.max(x,axis=0) # # 每列减去该列最大值
        y = np.exp(x)/np.sum(np.exp(x),axis=0)
        return y.T # # 转置回来 → (N, D)
    # 溢出处理策略 
    x = x - np.max(x) # 防止指数爆炸（溢出）
    return np.exp(x) / np.sum(np.exp(x))




# MSE-均方误差
def mean_square_error(y, t):
    return 0.5 * np.sum((y - t)**2)

# 交叉熵误差
def cross_entropy_error(y, t):
    if y.ndim == 1:
        t = t.reshape(1, t.size) # (1, n) 的二维矩阵
        y = y.reshape(1, y.size) # (1, n) 的二维矩阵
    # 如果数据是one-hot向量的情况，将t转换为顺序编码（类别标签）
    if t.size == y.size:
        t = t.argmax(axis=1) # 对每一行进行最大值索引
    n = y.shape[0]
    # 使用公式求出最终结果
    return -np.sum(np.log(y[np.arange(n), t] + 1e-10)) / n

# 测试
if __name__ == '__main__':
    x = np.array([0,1,2,3,4,5,-1,-2,-3,-4,-5])
    print(binary_step(x))
    print(sigmoid(x))
    print(np.tanh(x))
    print(relu(x))
    print(softmax0(x))
    X = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [-1, -2, -3]])
    print(softmax(X))



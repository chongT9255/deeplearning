# 编写一个简单的神经网络实现
# 参数自定义


import numpy as np
from common.functions import sigmoid,Identity

# 初始化神经网络
def init_network():
    # 神经网络的参数本质上是一个字典
    network = {}
    network['W1'] = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]]) # 输入层2个神经元，隐藏层3个神经元
    network['W2'] = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.5]]) # 隐藏层3个神经元，输出层2个神经元
    network['W3'] = np.array([[0.1, 0.3], [0.2, 0.4]]) # 输入2个神经元，输出2个神经元
    network['b1'] = np.array([0.1, 0.2, 0.3])
    network['b2'] = np.array([0.1, 0.2])
    network['b3'] = np.array([0.1, 0.2])
    return network

# 前向传播
def forward(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']
    # 输入层
    a1 = np.dot(x, W1) + b1 # 输入层 → 隐藏层
    z1 = sigmoid(a1) # 使用sigmoid激活函数
    a2 = np.dot(z1, W2) + b2 # 隐藏层1 → 隐藏层2
    z2 = sigmoid(a2) # 使用sigmoid激活函数
    a3 = np.dot(z2, W3) + b3 # 隐藏层2 → 输出层
    y = Identity(a3)
    return y


if __name__ == '__main__':
    network = init_network()
    print(forward(network, np.array([1, 0.5])))

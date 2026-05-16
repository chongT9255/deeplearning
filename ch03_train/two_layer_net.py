# 定义一个两层的神经网络
# 输入层、隐藏层、输出层
import numpy as np

from common.functions import softmax,sigmoid,cross_entropy_error
from common.gradient import numerical_gradient


class TwoLayerNet:
    # 初始化
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {}
        self.params["W1"] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params["b1"] = np.zeros(hidden_size)
        self.params["W2"] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params["b2"] = np.zeros(output_size)

    # 前向传播
    def forward(self, X):
        W1, W2 = self.params["W1"], self.params["W2"]
        b1, b2 = self.params["b1"], self.params["b2"]
        # 输入层
        a1 = np.dot(X, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        # 输出层
        y = softmax(a2)
        return y

    # 计算损失
    def loss(self, X, t):
        y = self.forward(X)
        return cross_entropy_error(y, t)

    # 计算准确率
    def accuracy(self, X, t):
        y_proba = self.forward(X) # 预测概率
        # 根据最大概率值，返回最大概率值的索引
        y = np.argmax(y_proba, axis=1)
        # 与正确标签进行比较，返回正确个数
        accuracy = np.sum(y == t) / X.shape[0]
        return accuracy

    # 梯度计算
    def numerical_gradient(self, X, t):
        # 定义目标函数
        loss_f = lambda w: self.loss(X, t)
        # 对每个参数，使用数值微分方法计算梯度
        grads = {}
        grads["W1"] = numerical_gradient(loss_f, self.params["W1"])
        grads["b1"] = numerical_gradient(loss_f, self.params["b1"])
        grads["W2"] = numerical_gradient(loss_f, self.params["W2"])
        grads["b2"] = numerical_gradient(loss_f, self.params["b2"])
        return grads

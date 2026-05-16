# 定义一个两层的神经网络
# 输入层、隐藏层、输出层
import numpy as np

from common.functions import softmax,sigmoid,cross_entropy_error
from common.gradient import numerical_gradient
from common.layers import *
from collections import OrderedDict # 导入有序字典类

class TwoLayerNet:
    # 初始化
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {}
        self.params["W1"] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params["b1"] = np.zeros(hidden_size)
        self.params["W2"] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params["b2"] = np.zeros(output_size)
        # 创建层对象
        self.layers = OrderedDict()
        self.layers["Affine1"] = Affine(self.params["W1"], self.params["b1"])
        self.layers["Relu1"] = Relu()
        self.layers["Affine2"] = Affine(self.params["W2"], self.params["b2"])
        # 最后一层单独创建
        self.lastLayer = SoftmaxWithLoss()

    # 前向传播
    def forward(self, X):
        for layer in self.layers.values():
            X = layer.forward(X) # 每一层的输出值为下一层的输入
        # 返回最后层的输出
        return X

    # 计算损失
    def loss(self, X, t):
        y = self.forward(X)
        # 最后一层返回的是损失值，返回的是标量
        loss = self.lastLayer.forward(y, t)
        return loss

    # 计算准确率
    def accuracy(self, X, t):
        y_pred = self.forward(X) # 预测值，越大预测概率越大
        # 根据最大概率值，返回最大概率值的索引
        y = np.argmax(y_pred, axis=1)
        # 判断标签的维度, 如果是二维，则取最大概率的索引
        if t.ndim != 1:
            t = np.argmax(t, axis=1)

        # 与正确标签进行比较，返回正确个数
        accuracy = np.sum(y == t) / X.shape[0]
        return accuracy

    # 梯度计算：数值微分计算方式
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

    # 梯度计算：反向传播
    def gradient(self, X, t):
        # 进行一次前向传播,直到计算损失
        loss = self.loss(X, t)
        # 反向传播
        dout = self.lastLayer.backward() # 获取最后一层的梯度,dout 默认值为1 ==》最后一层的导数为1 自己与自己求导

        # 将神经网络中的所有层翻转处理
        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        # 提取各层参数
        grads = {}
        grads["W1"], grads["b1"] = self.layers["Affine1"].dW, self.layers["Affine1"].db
        grads["W2"], grads["b2"] = self.layers["Affine2"].dW, self.layers["Affine2"].db
        return grads

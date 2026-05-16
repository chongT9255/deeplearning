import numpy as np
from common.functions import softmax,cross_entropy_error
from common.gradient import numerical_gradient


# 定义一个简单的神经网络类
class simpleNet:
    # 初始化
    def __init__(self):
        self.W = np.random.randn(2,3) # 权重矩阵初始化
    # 前向传播
    def forward(self,X):
        # 不考虑偏置
        a = X @ self.W
        y = softmax(a)
        return y
    # 损失函数
    def loss(self,X,t):
        y = self.forward(X)
        loss = cross_entropy_error(y,t)
        return loss

# 主流程
if __name__ == '__main__':
    # 1- 定义数据
    X = np.array([0.6,0.9])
    t = np.array([0,0,1]) # 三分类
    # 2- 定义网络
    net = simpleNet()

    # 3- 梯度计算
    f = lambda _: net.loss(X,t) # 定义损失函数，输入参数为权重矩阵w也可以 _
    # 不能直接使用net.loss 函数，因为函数的参数是多个，不能直接传入
    # f的传入参数在底层已经处理了 ，只需要传入权重矩阵w
    dW = numerical_gradient(f,net.W)
    print(dW)
    # [[0.44298612  0.10024204 - 0.54322816] # 这里输出的权重矩阵的梯度，和上面定义的权重矩阵W的形状一样
    #  [0.66447918  0.15036307 - 0.81484225]]

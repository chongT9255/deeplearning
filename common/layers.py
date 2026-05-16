
from common.functions import *

# Relu层
class Relu:
    def __init__(self):
        # 记录输入数据, 激活时为1，否则为0
        self.mask = None

    # 前向传播
    def forward(self, x):
        # 小于0的元素设置为 False
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out
    # 反向传播
    def backward(self,dout):
        dout[self.mask] = 0
        dx = dout
        return dx

# Sigmoid层
class Sigmoid:
    # 初始化
    def __init__(self):
        self.out = None

    # 前向传播
    def forward(self, x):
        out = sigmoid(x)
        self.out = out
        return out
    # 反向传播
    def backward(self, dout):
        # 输入的梯度, 乘以激活函数的导数
        dx = dout * (1.0 - self.out) * self.out
        return dx
# Affine 仿射层
class Affine:
    # 初始化
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.original_x_shape = None
        # 权重和偏置参数的导数
        self.dW = None
        self.db = None
    # 前向传播
    def forward(self, x):
        # 保存输入数据的形状
        self.original_x_shape = x.shape
        # 输入的x可能是任意维的，需要转为二维
        x = x.reshape(x.shape[0], -1)
        self.x = x
        out = np.dot(self.x, self.W) + self.b
        return out
    # 反向传播
    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)
        dx = dx.reshape(*self.original_x_shape)
        return dx

# 输出层
class SoftmaxWithLoss:
    # 初始化
    def __init__(self):
        self.loss = None
        self.y = None # softmax 的输出
        self.t = None # 监督标签

    # 前向传播
    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t)
        return self.loss
    # 反向传播
    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        # 监督数据是one-hot-vector的情况
        if self.t.size == self.y.size:
            dx = (self.y - self.t) / batch_size
        # 监督数据是标签的情况
        else:
            dx = self.y.copy()
            dx[np.arange(batch_size), self.t] -= 1 # 二维计算
            dx = dx / batch_size
        return dx
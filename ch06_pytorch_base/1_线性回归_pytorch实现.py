#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
import matplotlib.pyplot as plt

from torch import nn,optim # 模型 、损失函数、 优化器
from torch.utils.data import TensorDataset,DataLoader # 数据集 和 数据加载器

# 构建数据集
X = torch.randn(100,1)
w = torch.tensor([2.0])
b = torch.tensor([6.0])
# 随机噪声
noise = torch.randn(X.shape) * 0.5
Y = w * X + b + noise # 目标值

# 构造数据集
dataset = TensorDataset(X,Y)
dataloader = DataLoader(dataset=dataset,batch_size=10,shuffle=True)

# 构建模型
model = nn.Linear(in_features=1,out_features=1) # 输入神经网络的维度、输出神经网络的维度
# 损失函数
loss_fn = nn.MSELoss()
optimizer = optim.SGD(model.parameters(),lr=0.01) # 优化器，使用随机梯度下降
# 定义超参数
epoch_num = 500
loss_list = []

for epoch in range(epoch_num):
    total_loss = 0
    # iter_num = 0
    for x_train,y_train in dataloader:
        output = model(x_train)
        loss_value = loss_fn(output,y_train)

        """
        loss_value.item() - 从PyTorch张量中提取标量损失值（因为MSELoss返回的是张量，需要转换为Python数值）
        x_train.shape[0] - 获取当前批次的样本数量（batch size）
        为什么要相乘？
            PyTorch的MSELoss默认计算的是平均损失（即对一个批次内所有样本的损失求平均）
            为了得到整个epoch的准确平均损失，需要先还原出每个批次的总损失
            公式：批次总损失 = 批次平均损失 × 批次样本数
        为什么这样做？
            看total_loss/len(dataset) 最后用总损失除以整个数据集的样本数
            这样可以正确处理最后一个batch可能不满的情况（比如数据集100个样本，batch_size=10，刚好10个batch；但如果105个样本，最后一个batch只有5个样本）
            如果直接累加平均损失，会导致最后一个batch权重不正确
        """
        total_loss += loss_value.item() * x_train.shape[0] # 累加损失
        # iter_num += 1

        loss_value.backward() # 反向传播
        optimizer.step() # 更新参数
        optimizer.zero_grad()  # 维度清零
    # 计算本轮平均损失
    loss_list.append(total_loss/len(dataset)) # total_loss/iter_num 这种方式不能对批量数据进行平均（最后一个批次不一定是与前面一样）

# 打印参数
print("w:",model.weight)
print("b:",model.bias)

# 画图
fig,ax = plt.subplots(1,2,figsize=(12,4))
ax[0].plot(loss_list)
ax[0].set_title("Loss")
ax[0].set_ylabel("epoch")
ax[0].set_xlabel("loss")

ax[1].scatter(X,Y)
# y_pred = model.weight.item() * X + model.bias.item()
"""
RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
这个错误是因为 y_pred 是一个带有梯度信息的 PyTorch 张量（因为它是通过模型前向传播得到的），
📌而 matplotlib 在绘图时会尝试将其转换为 numpy 数组，但带梯度的张量不能直接调用 .numpy()。

解决方法： 需要在转换前使用 .detach() 分离梯度，或者使用 .detach().numpy()。
不过更简单的方法是让 matplotlib 自动处理，只需要确保张量不包含梯度信息。
y_pred = model(X)
ax[1].plot(X.detach().numpy(), y_pred.detach().numpy(), color="red")


另一种写法： 也可以在第71行就进行转换：
y_pred = model(X).detach().numpy()
ax[1].plot(X.numpy(), y_pred, color="red")

"""
y_pred = model(X).detach().numpy()
ax[1].plot(X,y_pred,color="red")
ax[1].set_title("Prediction")
ax[1].set_ylabel("Y")
ax[1].set_xlabel("X")
plt.show()


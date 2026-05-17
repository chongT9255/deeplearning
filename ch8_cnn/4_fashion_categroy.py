#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset,DataLoader

# 1. 加载数据
fashion_train = pd.read_csv('../data/fashion-mnist_train.csv')
fashion_test = pd.read_csv('../data/fashion-mnist_test.csv')
# 从数据中他提取X和y，并转成张量
# reshape(-1,1,28,28) : -1 表示自动计算（照片索引），1 表示通道数，28 表示图片宽度，28 表示图片高度
x_train = torch.tensor(fashion_train.iloc[:,1:].values,dtype=torch.float32).reshape(-1,1,28,28)
y_train = torch.tensor(fashion_train.iloc[:,0].values,dtype=torch.long)
x_test = torch.tensor(fashion_test.iloc[:,1:].values,dtype=torch.float32).reshape(-1,1,28,28)
y_test = torch.tensor(fashion_test.iloc[:,0].values,dtype=torch.long)
# 显示图片和标签信息
# plt.imshow(x_train[0,0,:,:],cmap='gray')
# print('标签为：',y_train[0])
# plt.show()
# print(y_train[0])
print(f"训练集大小：{x_train.shape[0]}")
print(f"测试集大小：{x_test.shape[0]}")

# 2. 创建数据集
train_dataset = TensorDataset(x_train,y_train)
test_dataset = TensorDataset(x_test,y_test)

# 3.创建模型
model = nn.Sequential(
    nn.Conv2d(1,6,kernel_size=5,stride=1,padding=2),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2,stride=2), # 池化层，砍一半

    nn.Conv2d(6,16,kernel_size=5,stride=1,padding=0),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2,stride=2),

    nn.Flatten(), # 展平

    nn.Linear(16*5*5,120),
    nn.Sigmoid(),

    nn.Linear(120,84),
    nn.Sigmoid(),

    nn.Linear(84,10)
)
# 创建一个随机张量，测试模型每层的形状
x = torch.rand(size=(1,1,28,28),dtype=torch.float32)
for layer in model:
    x = layer(x)
    print(layer.__class__.__name__,'输出维度：',x.shape)

# 4.模型训练和测试
def train_test(model,train_dataset,test_dataset,lr,epoch_num,batch_size, device):
    # 4.1.初始化相关操作
    def init_weight(layer):
        if isinstance(layer,nn.Linear) or isinstance(layer,nn.Conv2d): # 线性层或者卷积层 初始化
            nn.init.xavier_uniform_(layer.weight)
    # 4.1.1 模型参数初始化
    model.apply(init_weight)
    model.to(device)
    # 定义损失函数
    loss =  nn.CrossEntropyLoss()
    # 定义优化器
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_loader = DataLoader(test_dataset,batch_size=batch_size,shuffle=False)

    # 4.2 训练过程
    for epoch in range(epoch_num):
        model.train()
        train_loss = 0
        train_correct_num = 0
        for batch_idx,(X,y) in enumerate(train_loader):
            X,y = X.to(device),y.to(device)
            # 前向传播
            output = model(X)
            # 计算损失
            loss_value = loss(output,y)
            # 反向传播
            loss_value.backward()
            # 更新参数
            optimizer.step()
            # 梯度清零
            optimizer.zero_grad()

            # 累计损失
            train_loss += loss_value.item() * X.shape[0]
            # 累计预测正确 数
            train_correct_num += (output.argmax(dim=1) == y).sum().item()

            # 打印进度条 计算公式：（批次id+1）/ 训练数据集大小 * 50 =》 进度百分比
            print('\r',f"Epoch:{epoch + 1 :0>2}[{'=' * int((batch_idx + 1) / len(train_loader) * 50)}]",end='')
        # 本轮训练结束，计算平均训练误差和预测准确率
        this_loss = train_loss / len(train_dataset)
        this_train_acc = train_correct_num / len(train_dataset)

        # 4.3 测试过程
        model.eval()
        test_correct_num = 0
        # 迭代预测
        with torch.no_grad():# 测试模式下，不需要计算梯度
            for X,y in test_loader:
                X,y = X.to(device),y.to(device)
                output = model(X)
                pred = output.argmax(dim=1)
                test_correct_num += pred.eq(y).sum()
        # 计算预测准确率
        this_test_acc = test_correct_num / len(test_dataset)
        print(f"训练误差：{this_loss:.4f} 训练准确率：{this_train_acc:.4f} 测试准确率：{this_test_acc:.4f}")

# 5. 训练和测试
device = torch.device('xpu' if torch.xpu.is_available() else 'cpu')
# 定义超参数
lr = 0.01
epoch_num = 20
batch_size = 128
train_test(model,train_dataset,test_dataset,lr,epoch_num,batch_size=batch_size,device=device)

# 选取一个数据，进行测试对比
plt.imshow(x_test[666,0,:,:],cmap='gray')
plt.show()
print('标签为：',y_test[666]) # 显示图片和标签信息
# 预测
output = model(x_test[666].unsqueeze(0).to(device))
print('预测结果为：',output.argmax(dim=1))


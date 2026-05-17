#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
    房价预测案例-使用 神经网络 进行预测

"""

# 导入相关的包
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split # 划分数据集
from sklearn.compose import ColumnTransformer # 列转换器
from sklearn.pipeline import Pipeline # 管道操作
from sklearn.impute import SimpleImputer # 缺省值处理
from sklearn.preprocessing import StandardScaler,OneHotEncoder # 标准化处理 和 独热编码
from torch.utils.data import TensorDataset,DataLoader # 数据集 和 数据加载器


# 创建数据集
def create_dataset():
    # 1.从文件中读取数据
    data = pd.read_csv("../data/house_prices.csv")
    # print(data.head())
    # print(data.info()) # 1460
    # 2.去除无关列
    data.drop(['Id'],axis=1,inplace=True)
    # 3.划分特征和目标
    X = data.drop(['SalePrice'],axis=1)
    y = data['SalePrice']
    # 4.划分训练集和测试集
    x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    # 5.特征工程（特征转换）
    # 5.1 按照特征数据类型转换划分成数值型和类别型
    numerical_features = X.select_dtypes(exclude=['object', 'str']).columns # 提取数值型列名
    categorical_features = X.select_dtypes(include=['object', 'str']).columns
    # 5.2 定义列转换器
    # 5.2.1 数值型特征：用平均值填充缺失项、再进行标准化处理
    numerical_transformer = Pipeline(steps=[
        ('imputer',SimpleImputer(strategy='mean')),
        ('std',StandardScaler())
    ])
    # 5.2.2 类别型特征：用默认值填充缺失项、再进行独热编码
    categorical_transformer = Pipeline(steps=[
        ('imputer',SimpleImputer(strategy='constant',fill_value='NAN')),
        ('onehot',OneHotEncoder(handle_unknown='ignore'))
    ])
    # 5.2.3 组合转换器
    transformer = ColumnTransformer(
        transformers=[
            ('num',numerical_transformer,numerical_features),
            ('cat',categorical_transformer,categorical_features)
        ]
    )
    # 5.3 进行特征转换，构建新的列，组成最终的数据集
    x_train = transformer.fit_transform(x_train)
    x_test = transformer.transform(x_test)
    """
        将稀疏矩阵转换为普通数组（.toarray()）
        赋予有意义的列名（get_feature_names_out()）
        创建可读的 DataFrame，方便后续转换为 PyTorch Tensor
    """
    x_train = pd.DataFrame(x_train.toarray(),columns=transformer.get_feature_names_out())
    x_test = pd.DataFrame(x_test.toarray(),columns=transformer.get_feature_names_out())
    # 6. 构建Tensor数据集
    train_dataset = TensorDataset(torch.tensor(x_train.values,dtype=torch.float32),torch.tensor(y_train.values,dtype=torch.float32))
    test_dataset = TensorDataset(torch.tensor(x_test.values,dtype=torch.float32),torch.tensor(y_test.values,dtype=torch.float32))
    # 返回训练集和测试集，以及特征数量
    return train_dataset,test_dataset,x_train.shape[1]



# 主流程
# 1.加载数据
train_dataset,test_dataset,feature_num = create_dataset()
print(feature_num)
# 2.创建模型
model = nn.Sequential(
    nn.Linear(feature_num,128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128,1)
)

# 3.自定义损失函数（对数损失）
def log_rmse(y_pred,target):
    y_pred = torch.clamp(y_pred,1,float('inf')) # 防止出现负数
    mse = nn.MSELoss()
    return torch.sqrt( mse(torch.log(y_pred), torch.log(target)) )

# 4.模型训练和测试
def train_test(model,train_dataset,test_dataset,lr,epoch_num,batch_size, device):
    # 1.初始化相关操作
    def init_params(layer):
        if type(layer) == nn.Linear:
            nn.init.xavier_normal_(layer.weight)

    # 1.1 参数初始化
    model.apply(init_params)
    # 1.2 将模型加载到设备
    model.to(device)
    # 1.3 定义优化器
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)

    # 定义训练误差和测试误差变化列表
    train_loss_list = []
    test_loss_list = []

    # 2.模型训练
    for epoch in range(epoch_num):
        # 模型开启训练模式
        model.train()
        # 2.1 创建DataLoader
        train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
        train_loss_total = 0
        for batch_idx, (X,y) in enumerate(train_loader):
            # 将数据加载到设备
            X,y = X.to(device),y.to(device)
            # 前向传播
            y_pred = model(X)
            # 计算损失
            loss_value = log_rmse(y_pred.squeeze(),y) # 损失函数 y_pred.squeeze() 降低维度
            # 反向传播
            loss_value.backward()
            # 更新参数
            optimizer.step()
            # 梯度清零
            optimizer.zero_grad()

            # 累计损失
            train_loss_total += loss_value.item() * X.shape[0] #  * X.shape[0]: 乘以当前批次的样本数
        this_train_loss = train_loss_total / len(train_dataset)
        train_loss_list.append(this_train_loss)

        # 3.测试
        model.eval() # 开启测试模式
        # 3.1 创建DataLoader
        test_loader = DataLoader(test_dataset,batch_size=batch_size,shuffle=False)
        # 3.2 计算测试误差
        test_loss_total = 0
        # 测试模式下，不需要计算梯度
        with torch.no_grad():
            for X,y in test_loader:
                X,y = X.to(device),y.to(device)
                y_pred = model(X)
                loss_value = log_rmse(y_pred.squeeze(),y)
                test_loss_total += loss_value.item() * X.shape[0]
        this_test_loss = test_loss_total / len(test_dataset)
        test_loss_list.append(this_test_loss)

        print(f"epoch: {epoch+1}, train_loss: {this_train_loss:.2f}, test_loss: {this_test_loss:.2f}")
    return train_loss_list,test_loss_list

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# device = 'xpu'
device = torch.device(
    'cuda' if torch.cuda.is_available()
    else 'xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available()
    else 'cpu'
)
print(f"使用的是{device}进行训练")
# 5.超参数
lr = 0.1
epoch_num = 200
batch_size = 64
train_loss_list,test_loss_list = train_test(model,train_dataset,test_dataset,lr,epoch_num,batch_size,device)
# 6.画图
plt.plot(train_loss_list, 'r-', label='train loss',linewidth=3)
plt.plot(test_loss_list, 'k--', label='test loss',linewidth=2)
plt.legend()
plt.show()






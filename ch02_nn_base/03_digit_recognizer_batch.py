# 案例——手写数字识别
"""
   使用已经训练好的神经网络
   网络结构：
        层数：3
        权重矩阵：W1、W2、W2
        偏置矩阵：b1、b2、b3

    实现数据小批量计算
"""

# 引入相关模块
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler # 归一化
from common.functions import softmax,sigmoid
import joblib

# 实现数据导入和处理
def data_function():
    # 1- 导入数据
    data = pd.read_csv('../data/train.csv')
    # 2- 数据处理
    X = data.iloc[:,1:]
    y = data.iloc[:,0]
    # print(X.shape)
    # print(y.shape)
    # 3- 数据分割
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)
    # 4- 数据归一化
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_test,y_test # 本次属于学习代码，不需要训练

# 实现网络初始化
def init_network():
    network = joblib.load("../data/nn_sample")
    return network

# 实现前向传播
def forward(network,x):
    W1,W2,W3 = network['W1'],network['W2'],network['W3']
    b1,b2,b3 = network['b1'],network['b2'],network['b3']
    a1 = np.dot(x,W1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1,W2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2,W3) + b3
    y = softmax(a3)
    return y



if __name__ == '__main__':
    # 1- 获取数据
    X,y = data_function()

    # 2- 初始化网络
    network = init_network()


    # 3- 批量计算
    batch_size = 100
    accuracy_cnt = 0
    n = y.shape[0]

    for i in range(0,n,batch_size):
        X_batch = X[i:i+batch_size]
        y_proda = forward(network,X_batch)
        # 对结果数据获取最大值索引
        y_pred = np.argmax(y_proda,axis=1)
        # 累加计算准确的条数
        accuracy_cnt += np.sum(y_pred == y[i:i+batch_size])

    # 4- 模型评估
    accuracy = accuracy_cnt/n
    print('Accuracy：', accuracy)
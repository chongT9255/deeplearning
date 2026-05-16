import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def get_data():
    # 1- 导入数据
    data = pd.read_csv('../data/train.csv')
    # 2- 数据处理
    X = data.iloc[:,1:]
    y = data.iloc[:,0]
    # print(X.shape)
    # print(y.shape)
    # 数据分割
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

    # 3- 数据归一化
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    # 4- 将数据都转化为ndarray
    # X_train = np.array(X_train)
    # X_test = np.array(X_test)
    y_train = y_train.values
    y_test = y_test.values

    return  X_train,X_test,y_train,y_test
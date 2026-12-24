# 16-1 카피
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader, Dataset
from torchvision.datasets import MNIST
import pandas as pd

# import warnings
# warnings.filterwarnings('ignore')

################# 랜덤 고정 ##################
SEED = 333
random.seed(SEED) # python 고정
np.random.seed(SEED)  # numpy 고정
torch.manual_seed(SEED)  # torch 고정
torch.cuda.manual_seed(SEED)  # cuda 고정
#############################################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device:', DEVICE)


#1. 데이터
path = './_data/netflix/'
train_csv = pd.read_csv(path + 'train.csv')
test_csv = pd.read_csv(path + 'test.csv')

# print(train_csv.shape) #(967, 6)
# print(train_csv.info())

# Data columns (total 6 columns):
#  #   Column  Non-Null Count  Dtype
# ---  ------  --------------  -----
#  0   Date    967 non-null    str  
#  1   Open    967 non-null    int64
#  2   High    967 non-null    int64
#  3   Low     967 non-null    int64
#  4   Volume  967 non-null    int64
#  5   Close   967 non-null    int64
# dtypes: int64(5), str(1)
# memory usage: 45.5 KB
# None

# print(train_csv.describe())

#              Open        High         Low        Volume       Close
# count  967.000000  967.000000  967.000000  9.670000e+02  967.000000
# mean   223.923475  227.154085  220.323681  9.886233e+06  223.827301
# std    104.455030  106.028484  102.549658  6.467710e+06  104.319356
# min     81.000000   85.000000   80.000000  1.616300e+06   83.000000
# 25%    124.000000  126.000000  123.000000  5.638150e+06  124.000000
# 50%    194.000000  196.000000  192.000000  8.063300e+06  194.000000
# 75%    329.000000  332.000000  323.000000  1.198440e+07  327.500000
# max    421.000000  423.000000  413.000000  5.841040e+07  419.000000


from torch.utils.data.dataset import Dataset, TensorDataset
from torch.utils.data import DataLoader

class Custom_Dataset(Dataset):
    def __init__(self, df, timesteps=30):
        self.train_csv = df
        self.x = self.train_csv.iloc[:, 1:4].to_numpy(np.float32)
        self.x = (self.x - np.min(self.x, axis=0)) / (np.max(self.x, axis=0) -np.min(self.x, axis=0)) #MINMAXSCAiling

        self.y = self.train_csv['Close'].to_numpy(np.float32)
        self.timesteps = timesteps


    def __len__(self):
        return len(self.x) - self.timesteps #+1
    # +1을 하지 않는 이유 : 마지막 시점의 다음날을 데이터의 정답으로 쓸거야

    def __getitem__(self, idx): 
        x = self.x[idx : idx + self.timesteps] #0~29번째
        y = self.y[idx + self.timesteps] #30번째
        return x, y


custom_dataset = Custom_Dataset(df=train_csv, timesteps=30)
train_loader = DataLoader(custom_dataset, batch_size=32, shuffle=True)

for batch_idx, (xb, yb) in enumerate(train_loader):
    print("===== 배치 : ", batch_idx, "=====")
    print("x :", xb.shape)
    print("y :", yb.shape)

#     ===== 배치 :  0 =====
# x : torch.Size([32, 30, 3])
# y : torch.Size([32])

#2. 모델
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()

                          #unit    (timesteps, input_dim)
        # model.add(SimpleRNN(32, input_shape=3,1)) 
        self.rnn_layer1 = nn.LSTM(                    
            input_size=3,
            hidden_size=64, #우리가 아는 아웃풋노드의 갯수(unit)
            batch_first=True, # 디폴트 = False, 처음에는 True로 넣어준다
            # True = (batch, timesteps, input_dim)
            # False = (timesteps, batch, input_dim) => 디폴트
        )


        #self.rnn_layer = nn.RNN(1, 32, batch_first=True) 동일
        self.fc1 = nn.Linear(64, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.rnn_layer1(x) 
        x = x[:, -1, :]
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

model = LSTM().to(DEVICE)

from torchinfo import summary
summary(model, (10,30,3))

# ==========================================================================================
# LSTM                                     [10, 1]                   --
# ├─LSTM: 1-1                              [10, 30, 64]              17,664
# ├─Linear: 1-2                            [10, 16]                  1,040
# ├─Linear: 1-3                            [10, 8]                   136
# ├─ReLU: 1-4                              [10, 8]                   --
# ├─Linear: 1-5                            [10, 1]                   9
# ==========================================================================================
# Total params: 18,849
# Trainable params: 18,849
# Non-trainable params: 0
# Total mult-adds (Units.MEGABYTES): 5.31
# ==========================================================================================
# Input size (MB): 0.00
# Forward/backward pass size (MB): 0.16
# Params size (MB): 0.08
# Estimated Total Size (MB): 0.23
# ==========================================================================================


import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '| 사용 DEVICE :', DEVICE)

#1. 데이터
datasets = fetch_california_housing()
x = datasets.data
y = datasets.target.reshape(-1, 1)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42
)

# train 데이터로만 scaler를 학습하고, 같은 scaler로 test 데이터를 변환합니다.
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
x_test = torch.tensor(x_test, dtype=torch.float32, device=DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32, device=DEVICE)

train_dataset = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

print('train shape:', x_train.shape, y_train.shape)
print('test shape:', x_test.shape, y_test.shape)

#2. 모델구성
model = nn.Sequential(
    nn.Linear(x_train.shape[1], 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, train_loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(x_batch)

    return total_loss / len(train_loader.dataset)

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    if epoch % 10 == 0:
        print('epoch : {}, loss: {}'.format(epoch, loss))


#4. 평가, 예측
model.eval()
with torch.no_grad():
    y_predict = model(x_test)
    test_loss = criterion(y_predict, y_test)
    test_rmse = torch.sqrt(test_loss)

print('테스트 MSE :', test_loss.item())
print('테스트 RMSE :', test_rmse.item())
print('테스트 예측값 :', y_predict[:10].cpu().squeeze(1).numpy())
print('실제값 :', y_test[:10].cpu().squeeze(1).numpy())

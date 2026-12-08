import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '| 사용 DEVICE :', DEVICE)

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10], dtype=np.float32).reshape(-1, 1)
y = np.array([1,2,3,4,5,6,7,8,9,10], dtype=np.float32).reshape(-1, 1)

# 싸이킷런으로 train 데이터와 test 데이터를 분리합니다.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)
print('train shape:', x_train.shape, y_train.shape)
print('test shape:', x_test.shape, y_test.shape)

x_train = torch.FloatTensor(x_train).to(DEVICE)
y_train = torch.FloatTensor(y_train).to(DEVICE)
x_test = torch.FloatTensor(x_test).to(DEVICE)
y_test = torch.FloatTensor(y_test).to(DEVICE)

#2. 모델구성
model = nn.Linear(1, 1).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()

    hypothesis = model(x)
    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 1000
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    if epoch % 100 == 0:
        print('epoch : {}, loss: {}'.format(epoch, loss))


#4. 평가, 예측
model.eval()
with torch.no_grad():
    y_predict = model(x_test)
    test_loss = criterion(y_predict, y_test)

print('테스트 loss :', test_loss.item())
print('테스트 입력값 :', x_test.cpu().squeeze(1).numpy())
print('테스트 예측값 :', y_predict.cpu().squeeze(1).numpy())
print('실제값 :', y_test.cpu().squeeze(1).numpy())

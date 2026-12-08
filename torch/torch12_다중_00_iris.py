import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '| 사용 DEVICE :', DEVICE)

#1. 데이터
datasets = load_iris()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state=337,
    stratify=y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

#2. 모델구성 
model = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 3),   
).to((DEVICE))

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, x, y):
    #model.train()  # 모델을 학습 모드로 설정
    optimizer.zero_grad()  # 기울기 초기화
    hypothesis = model(x)  # 모델에 입력 데이터를 전달하여 예측값 계산
    loss = criterion(hypothesis, y)  # 손실 계산

    loss.backward()  # 역전파 수행하여 기울기 계산
    optimizer.step()  # 가중치 업데이트

    return loss.item()  # 손실값 반환

epochs = 200
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    if epoch % 10 == 0:
        print('epoch : {}, loss : {:.8f}'.format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()  # 모델을 평가 모드로 설정
    with torch.no_grad():  # 평가 시에는 기울기 계산을 하지 않음
        hypothesis = model(x)  # 모델에 입력 데이터를 전달하여 예측값 계산
        loss = criterion(hypothesis, y)  # 손실 계산
    return loss.item()  # 손실값 반환

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss : ", last_loss)

y_predict = model(x_test)
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()

acc = accuracy_score(y_test, y_predict)
print('acc:',acc)


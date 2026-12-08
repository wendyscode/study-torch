import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '| 사용 DEVICE :', DEVICE)
#torch : 2.15.0+cu132 | 사용 DEVICE : cuda

#1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    # train_size=0.7, #디폴트는0.75/0.25
    # test_size=0.3,  # 하나만 써도된다 
    # shuffle=True,  # 디폴트는 섞는다.
    random_state=333, #랜덤 숫자를 넣는다/ 랜덤숫자에따라 똑같은 숫자가 나옴 
    stratify=y # y의 비율에 맞춰서 나눠준다.
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.FloatTensor(x_train, dtype = torch.float32).to(DEVICE)
x_test = torch.FloatTensor(x_test, dtype = torch.float32).to(DEVICE)
y_train = torch.FloatTensor(y_train, dtype = torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test, dtype = torch.float32).unsqueeze(1).to(DEVICE)

print("================================================================")
print(x_train.dtype)
print(x_train.shape, y_train.shape) # torch.Size([398, 30]) torch.Size([398, 1])
print(x_test.size(), y_test.size()) # torch.Size([171, 30]) torch.Size([171, 1])
print(type(x_train))
print("================================================================")


#2. 모델구성 
model = nn.Sequential(
    nn.Linear(30, 64),
    nn.Linear(64, 32),
    nn.Linear(32, 32),
    nn.Linear(32, 32),
    nn.Linear(32,16),
    nn.Linear(16, 1),
    nn.Sigmoid()
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.BCELoss() # 이진분류에서는 BCE를 사용한다.
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train()  # 훈련모드(디폴트)
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)   # loss= mse() 시그마(y-hypothesis)^2/n

    loss.backward() # 기울기(gradient)값까지만 계산.

    optimizer.step()  # 가중치 갱신이 들어간다~

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer , x_train, y_train)
    print('epoch : {}, loss: {}'. format(epoch, loss))


# 4. 평가, 예측
# loss = model.evaluate(x,y)
def evaluate(model,criterion, x, y):
    model.eval()   # 평가 모드. (dropout 과 batchnorm을 배제)

    with torch.no_grad():
        y_predict=model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x,y)
print('최종 loss :', last_loss)

y_predict = (model(x_test)) 
# print(y_predict.dtype))
# print(type(y_predict))
# print(y_predict[:0])
y_test = (y_predict.detach().cpu().numpy())
# print(y_predict[:10])
y_predict = np.round(y_predict)

acc = accurcay_score(y_test, y_predict.detach().cpu().numpy())
print('acc :', acc)

result = model((torch.Tensor([[10, 1.3, 0]]).to(DEVICE) - x_mean)/x_std)
print('예측값 : ', result)
print('예측값 : ', result.item())

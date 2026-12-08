import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '| 사용 DEVICE :', DEVICE)

# 1. 데이터
x = np.array([[1,2,3,4,5,6,7,8,9,10],
                  [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.5, 1.4, 1.3],
                  [9,8,7,6,5,4,3,2,1,0]]).T
y = np.array([1,2,3,4,5,6,7,8,9,10])

# x = torch.FloatTensor(x)
# print(x)
# print(x.shape)  # torch.Size([3])
# print(x.size()) # torch.Size([3])

x = torch.FloatTensor(x).to(DEVICE)
print(x)
print(x.shape)
print(x.size())

y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
print(y.size())


# # 요즘은 이렇게 쓴다
# x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
# y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
# print(x)
# print(y)
# print(x.size())
# print(y.size())


############## Standard Scaling ################
x_mean = torch.mean(x)
x_std = torch.std(x)
x = (x-x_mean)/x_std

# 2. 모델 구성
# tensorflow
# model = Sequential()
# model.add(Dense(1, input_dim=1))  # 아웃풋, 인풋

# torch
# model = nn.Linear(1,1).to(DEVICE)  # 인풋, 아웃풋
model = nn.Sequential(
    nn.Linear(3,5),
    nn.Linear(5,4),
    nn.Linear(4,3),
    nn.Linear(3,2),
    nn.Linear(2,1),
).to(DEVICE)

# 3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()
# optimizer = optim.Adammodel.parameters(), lr=0.01)
optimizer = optim.Adam(model.parameters(), lr=0.5)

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
    loss = train(model, criterion, optimizer , x, y)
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

# [[10, 1.3, 0]]

result = model((torch.Tensor([[10, 1.3, 0]]).to(DEVICE) - x_mean)/x_std)
print('예측값 : ', result)
print('예측값 : ', result.item())

# 최종 loss : 0.000152839464135468
# 4의 예측값 :  tensor([[4.0131]], grad_fn=<AddmmBackward0>)
# 4의 예측값 :  4.013094425201416
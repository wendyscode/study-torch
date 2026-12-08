import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(0)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '| 사용 DEVICE :', DEVICE)

# x 하나로부터 3개의 출력값을 예측합니다.
x = np.array(range(10), dtype=np.float32).reshape(-1, 1)
y = np.array([[1,2,3,4,5,6,7,8,9,10],
             [10,9,8,7,6,5,4,3,2,1],
             [9,8,7,6,5,4,3,2,1,0]]).transpose().astype(np.float32)
print(x.shape, y.shape) #(10, 1) (10, 3)

x = torch.FloatTensor(x).to(DEVICE)
y = torch.FloatTensor(y).to(DEVICE)

# 2. 모델구성
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.ReLU(),
    nn.Linear(5, 3),
).to(DEVICE)

# 3. 컴파일, 훈련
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
    loss = train(model, criterion, optimizer, x, y)
    if epoch % 100 == 0:
        print('epoch : {}, loss: {}'.format(epoch, loss))


# 4. 평가, 예측
model.eval()
with torch.no_grad():
    y_predict = model(x)
    loss = criterion(y_predict, y)
    result = model(torch.FloatTensor([[10]]).to(DEVICE))

print('최종 loss :', loss.item())
print('results:', result.cpu().numpy())

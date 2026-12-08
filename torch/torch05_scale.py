import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 DEVICE :', DEVICE)


x = np.array([1,2,3])
y = np.array([1,2,3])

x = torch.FloatTensor(x)
print(x)       # tensor([1., 2., 3.])
print(x.shape) # torch.Size([3])
print(x.size()) #torch.Size([3])

# 차원을 -1, 1로 바꾸는 법
# x = torch.FloatTensor(x).unsqueeze(1) #지정한 자리에 차원을 하나 더 늘려줌.
# print(x)
# tensor([[1.],
#         [2.],
#         [3.]])

# y = torch.FloatTensor(y).unsqueeze(1) #지정한 자리에 차원을 하나 더 늘려줌.
# print(y.size())


# 요즘은...
x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)
print(x)
print(x.size())

############################### Stancard Scaling #####################################
x_mean = torch.mean(x)
x_std = torch.std(x)
x = (x - x_mean) / x_std
###################################################################################



#model
# model = Sequential()
# model.add(Dense(1, input_dim=1))  #아웃풋, 인풋
model = nn.Linear(1,1).to(DEVICE)    # 인풋(x), 아웃풋(y) Dense층

#compile
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()    # loss를 criterion로 많이 표현함. 
# optimizer = optim.Adam(model.parameters, lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01) #Stochastic gradient decent 확률적 경사 하강법


#텐서플로우는 배치단위로 그라디언트를 누적, 토치는 그라디언트 누적
def train(model, criterion, optimizer, x, y):  # 1 epoch돌린 효과
    model.train() # 호출하지 않아도 기본모드임.
    # 기울기 += 기울기new   -> 가중누적
    optimizer.zero_grad()
    hypothesis = model(x)   #순전파 hypothesis는 예측값
    #loss가 있어야 기울기를 계산할 수 있음.
    loss = criterion(hypothesis, y)  # loss = mse()  시그마(y-hypothesis)^2/n
    
    loss.backward()   # 역전파의 기울기(gradient)값까지만 계산. 기울기 = Loss를 w로 미분한값
    optimizer.step()  # 가중치 갱신

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print('epoch: {}, loss : {}'.format(epoch, loss))

# evaluate
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):  #optimizer가 빠져있음. (학습이 아니므로 optimizer가 필요없음.)
    model.eval() # 평가모드 (DropOut, BatchNormalization이 없이 동작)

    with torch.no_grad(): #그라디언트 갱신이 되지 않도록 함.
        y_predict = model(x)
        loss2 = criterion(y_predict, y)
    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss : ", last_loss)

result = model(torch.Tensor([[4]]).to(DEVICE))
print(result.item())
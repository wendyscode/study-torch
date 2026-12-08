import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch:", torch.__version__, "| 사용 DEVICE:", DEVICE)

# 입력 하나로부터 세 개의 값을 동시에 예측합니다.
x_np = np.arange(10, dtype=np.float32).reshape(-1, 1)
y_np = np.array([
    [1, 10, 9], [2, 9, 8], [3, 8, 7], [4, 7, 6], [5, 6, 5],
    [6, 5, 4], [7, 4, 3], [8, 3, 2], [9, 2, 1], [10, 1, 0],
], dtype=np.float32)

x = torch.tensor(x_np, dtype=torch.float32, device=DEVICE)
y = torch.tensor(y_np, dtype=torch.float32, device=DEVICE)

# 입력 표준화: 새 입력에도 같은 평균과 표준편차를 적용합니다.
x_mean = x.mean()
x_std = x.std()
x_scaled = (x - x_mean) / x_std

model = nn.Sequential(
    nn.Linear(1, 8),
    nn.Tanh(),
    nn.Linear(8, 3),
).to(DEVICE)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.03)

def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()
    prediction = model(x)
    loss = criterion(prediction, y)
    loss.backward()
    optimizer.step()
    return loss.item()

epochs = 1000
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_scaled, y)
    if epoch == 1 or epoch % 100 == 0:
        print(f"epoch: {epoch}, loss: {loss:.6f}")

model.eval()
with torch.no_grad():
    final_loss = criterion(model(x_scaled), y).item()
    new_x = torch.tensor([[10.0]], dtype=torch.float32, device=DEVICE)
    result = model((new_x - x_mean) / x_std)

print("최종 loss:", final_loss)
print("x=10의 예측값 [11, 0, -1]:", result.cpu().numpy())

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import os
# 加载数据
data = pd.read_csv('data/gandou.csv')
x = data.iloc[:, :-1]
y = data.iloc[:, -1]

# 检查标签分布
print("标签分布:")
print(y.value_counts().sort_index())

# 划分数据集 (训练:验证:测试 = 6:2:2)
x_train, x_temp, y_train, y_temp = train_test_split(
    x, y, test_size=0.4, random_state=42, stratify=y
)
x_val, x_test, y_val, y_test = train_test_split(
    x_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"训练集: {len(x_train)}, 验证集: {len(x_val)}, 测试集: {len(x_test)}")

# 标准化
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_val_scaled = scaler.transform(x_val)
x_test_scaled = scaler.transform(x_test)

# 转张量
x_train_tensor = torch.FloatTensor(x_train_scaled)
y_train_tensor = torch.LongTensor(y_train.values)
x_val_tensor = torch.FloatTensor(x_val_scaled)
y_val_tensor = torch.LongTensor(y_val.values)
x_test_tensor = torch.FloatTensor(x_test_scaled)
y_test_tensor = torch.LongTensor(y_test.values)

# DataLoader
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# 定义模型
class ImprovedModel(nn.Module):
    def __init__(self, input_dim=16, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        return self.network(x)

model = ImprovedModel()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)

# 训练
num_epochs = 200
best_val_acc = 0
patience = 30
wait = 0

for epoch in range(num_epochs):
    # 训练
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    # 验证
    model.eval()
    with torch.no_grad():
        val_outputs = model(x_val_tensor)
        _, val_pred = torch.max(val_outputs, 1)
        val_acc = (val_pred == y_val_tensor).sum().item() / len(y_val_tensor)
    
    scheduler.step(val_acc)
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader):.4f}, Val Acc: {val_acc:.4f}")
    
    # 早停和保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_model.pth')
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f"早停于 epoch {epoch+1}, 最佳验证准确率: {best_val_acc:.4f}")
            break

# 加载最佳模型并测试
model.load_state_dict(torch.load('best_model.pth'))
model.eval()
with torch.no_grad():
    test_outputs = model(x_test_tensor)
    _, test_pred = torch.max(test_outputs, 1)
    test_acc = (test_pred == y_test_tensor).sum().item() / len(y_test_tensor)
    print(f"\n测试集准确率: {test_acc*100:.2f}%")

# 保存模型
size_mb = os.path.getsize('best_model.pth') / (1024 * 1024)
print(f"模型大小: {size_mb:.2f} MB")
print("所有任务已完美完成！")
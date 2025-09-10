import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from GCNetMamba import VSSM as medmamba
import sys

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
batch_size = 8
epochs = 100
learning_rate = 0.001

data_transform = {
    "train": transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ]),
    "val": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
}

train_dataset = datasets.ImageFolder(root=r"", transform=data_transform["train"])
val_dataset = datasets.ImageFolder(root=r"", transform=data_transform["val"])

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 获取类别信息并保存为 JSON
flower_list = train_dataset.class_to_idx
cla_dict = {v: k for k, v in flower_list.items()}
with open('class_indices.json', 'w') as json_file:
    json.dump(cla_dict, json_file, indent=2)

# 加载模型
net = medmamba(num_classes=2)
net.to(device)

# 损失函数和优化器
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=learning_rate)

# 训练过程
best_acc = 0.0
train_loss = []
accuracy = []

for epoch in range(epochs):
    # 训练
    net.train()
    running_loss = 0.0
    train_bar = tqdm(train_loader, file=sys.stdout)

    for step, data in enumerate(train_bar):
        images, labels = data
        optimizer.zero_grad()
        outputs = net(images.to(device))
        loss = loss_function(outputs, labels.to(device))
        loss.backward()
        optimizer.step()

        # 打印训练损失
        running_loss += loss.item()
        train_bar.desc = f"Train epoch[{epoch+1}/{epochs}] loss:{loss:.3f}"

    # 验证
    net.eval()
    acc = 0.0
    with torch.no_grad():
        val_bar = tqdm(val_loader, file=sys.stdout)
        for val_data in val_bar:
            val_images, val_labels = val_data
            outputs = net(val_images.to(device))
            predict_y = torch.max(outputs, dim=1)[1]
            acc += torch.eq(predict_y, val_labels.to(device)).sum().item()

    val_accuracy = acc / len(val_dataset)
    train_loss.append(running_loss / len(train_loader))
    accuracy.append(val_accuracy)

    print(f"[Epoch {epoch+1}/{epochs}] train_loss: {running_loss/len(train_loader):.3f} val_accuracy: {val_accuracy:.3f}")

    # # 保存模型
    # if val_accuracy > best_acc:
    #     best_acc = val_accuracy
    #     torch.save(net.state_dict(), save_path)

# 绘制训练损失和准确率
x = list(range(epochs))
plt.plot(x, accuracy, label='Validation Accuracy')
plt.plot(x, train_loss, label='Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Metric')
plt.legend()
plt.show()

print("Training Complete!")

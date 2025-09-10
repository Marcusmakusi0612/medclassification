import os

import thop
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from tqdm import tqdm  # 进度条
import torch.nn.functional as F

# 导入你的 GCNet 模型
from GCNet import GlobalLocalFilter, gnconv

# **1. 数据预处理**
data_dir = r"F:\vitual scalpel\muti-model\MedMamba-main\datasets\blood cell"
batch_size = 8
num_workers = 0
img_size = 224

# 数据增强
train_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

val_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# 加载数据
train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, 'train'), transform=train_transform)
val_dataset = datasets.ImageFolder(root=os.path.join(data_dir, 'val'), transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# 获取类别数
num_classes = len(train_dataset.classes)
print("类别数:", num_classes, "类别名称:", train_dataset.classes)


class GCNetClassifier(nn.Module):
    def __init__(self, num_classes):
        super(GCNetClassifier, self).__init__()
        self.input_proj = nn.Conv2d(3, 64, kernel_size=1)  # 3通道 -> 64通道
        self.backbone = gnconv(dim=64)  # 主干网络
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.input_proj(x)  # 先把 3 通道转换成 64 通道
        x = self.backbone(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# **3. 训练 & 评估**
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GCNetClassifier(num_classes).to(device)

# 定义损失函数 & 优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)


# **训练函数**
def train(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    for images, labels in tqdm(train_loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_acc = correct / total * 100
    return train_loss, train_acc


# **验证函数**
def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = running_loss / len(val_loader)
    val_acc = correct / total * 100
    return val_loss, val_acc


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GCNetClassifier(num_classes).to(device)

    # 定义损失函数 & 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

    num_epochs = 20
    best_acc = 0.0

    # for epoch in range(num_epochs):
    #     print(f"\nEpoch {epoch+1}/{num_epochs}")
    #
    #     train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
    #     val_loss, val_acc = validate(model, val_loader, criterion, device)
    #
    #     print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
    #     print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    #
    #     # ✅ 保存最佳模型
    #     if val_acc > best_acc:
    #         best_acc = val_acc
    #         torch.save(model.state_dict(), "best_gcnet_model.pth")
    #         print("✅ Best model saved!")

    # print("\nTraining complete! 🎉")
    def compute_flops_params():
        input_tensor = torch.randn(1, 3, 128, 128).to(device)  # 输入大小与训练时一致
        macs, params = thop.profile(model, inputs=(input_tensor,))  # 计算FLOPs和参数数量
        print(f"FLOPs: {macs / 1e9:.2f} GFLOPs")
        print(f"Parameters: {params / 1e6:.2f} M")

    compute_flops_params()
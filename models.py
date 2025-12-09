import torch
from torch import nn

# -------------------------
# ネットワーク定義
# -------------------------
class MyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(28*28, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)


# -------------------------
# 1エポック分の学習
# -------------------------
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    total_correct = 0
    total_num = 0

    for x, t in dataloader:
        x, t = x.to(device), t.to(device)

        optimizer.zero_grad()
        y = model(x)

        loss = criterion(y, t)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        pred = y.argmax(dim=1)
        total_correct += (pred == t).sum().item()
        total_num += x.size(0)

    avg_loss = total_loss / total_num
    avg_acc = total_correct / total_num
    return avg_loss, avg_acc


# -------------------------
# 1エポック分の val loss / acc
# -------------------------
def valid_one_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_correct = 0
    total_num = 0

    with torch.no_grad():
        for x, t in dataloader:
            x, t = x.to(device), t.to(device)
            y = model(x)
            loss = criterion(y, t)

            total_loss += loss.item() * x.size(0)
            pred = y.argmax(dim=1)
            total_correct += (pred == t).sum().item()
            total_num += x.size(0)

    avg_loss = total_loss / total_num
    avg_acc = total_correct / total_num
    return avg_loss, avg_acc

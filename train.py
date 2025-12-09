import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import time

from models import MyNet, train_one_epoch, valid_one_epoch

batch_size = 64
n_epochs = 20
learning_rate = 1e-3

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform)

test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MyNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

train_loss_list = []
val_loss_list = []
train_acc_list = []
val_acc_list = []

for epoch in range(1, n_epochs + 1):
    print(f"epoch {epoch}/{n_epochs}")

    time_start = time.time()

    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )

    time_end = time.time()
    print(f"  training loss: {train_loss:.3f} ({time_end - time_start:.3f}s)")

    time_start = time.time()

    val_loss, val_acc = valid_one_epoch(
        model, test_loader, criterion, device
    )

    time_end = time.time()
    print(f"  training loss: {train_loss:.3f} ({time_end - time_start:.3f}s)")

    train_loss_list.append(train_loss)
    val_loss_list.append(val_loss)
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)

    print(f"  val loss: {val_loss:.4f}, train acc: {train_acc:.4f}, val acc: {val_acc:.4f}")

epochs = list(range(1, n_epochs + 1))

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss_list, label="train loss")
plt.plot(epochs, val_loss_list, label="val loss")
plt.xlabel("epochs")
plt.ylabel("loss")
plt.grid()
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, train_acc_list, label="train acc")
plt.plot(epochs, val_acc_list, label="val acc")
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.grid()
plt.legend()

plt.tight_layout()
plt.show()



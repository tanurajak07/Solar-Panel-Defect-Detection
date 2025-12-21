
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets
from torchvision.models import mobilenet_v2
from torch.utils.data import DataLoader

from preprocess import get_train_transform, get_val_transform

TRAIN_DIR = "/kaggle/input/pv-panel-defect-dataset/train"
VAL_DIR   = "/kaggle/input/pv-panel-defect-dataset/val"

BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = datasets.ImageFolder(
    TRAIN_DIR, transform=get_train_transform()
)
val_dataset = datasets.ImageFolder(
    VAL_DIR, transform=get_val_transform()
)

class_names = train_dataset.classes
num_classes = len(class_names)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {running_loss/len(train_loader):.4f}")

# Save model
torch.save(model.state_dict(), "solar_defect_model.pth")
print("Training completed & model saved.")
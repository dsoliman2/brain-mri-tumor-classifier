import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# =========================
# 1. CONFIG
# =========================
DATA_DIR = "data"   # contains "yes/" and "no/"
BATCH_SIZE = 32
IMG_SIZE = 224
EPOCHS = 5
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 2. DATA PIPELINE
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # pretrained ImageNet norms
                         std=[0.229, 0.224, 0.225])
])

# Torchvision's ImageFolder expects:
# data/train/yes, data/train/no
# data/val/yes, data/val/no
train_dataset = datasets.ImageFolder(root=os.path.join(DATA_DIR, "Training"), transform=transform)
val_dataset   = datasets.ImageFolder(root=os.path.join(DATA_DIR, "Testing"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# 3. MODEL
# =========================
# Use transfer learning with pretrained ResNet18
model = models.resnet18(pretrained=True)

# Freeze backbone (optional)
for param in model.parameters():
    param.requires_grad = False

# Replace final layer (binary classification)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

model = model.to(DEVICE)

# =========================
# 4. LOSS & OPTIMIZER
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LR)

# =========================
# 5. TRAIN LOOP
# =========================
def train_model():
    for epoch in range(EPOCHS):
        model.train()
        running_loss, running_corrects = 0.0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        validate()

# =========================
# 6. VALIDATION
# =========================
def validate():
    model.eval()
    running_corrects = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)

    acc = running_corrects.double() / len(val_dataset)
    print(f"Validation Acc: {acc:.4f}")

# =========================
# 7. RUN
# =========================
if __name__ == "__main__":
    train_model()
    torch.save(model.state_dict(), "mri_classifier.pth")
    print("✅ Training complete. Model saved as mri_classifier.pth")


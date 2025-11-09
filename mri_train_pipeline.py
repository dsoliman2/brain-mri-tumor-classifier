import os
import shutil
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# =========================
# 1. CONFIG
# =========================
DATA_DIR = "data"          # original dataset with yes/ and no/
OUTPUT_DIR = "data_split"  # folder to create Training/Testing
SPLIT_RATIO = 0.8          # 80% train, 20% test
BATCH_SIZE = 32
IMG_SIZE = 224
EPOCHS = 5
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSES = ["yes", "no"]

# =========================
# 2. SPLIT DATASET
# =========================
print("🔹 Splitting dataset...")
for split in ["Training", "Testing"]:
    for cls in CLASSES:
        split_path = os.path.join(OUTPUT_DIR, split, cls)
        os.makedirs(split_path, exist_ok=True)

for cls in CLASSES:
    src_dir = os.path.join(DATA_DIR, cls)
    images = os.listdir(src_dir)
    random.shuffle(images)

    split_idx = int(len(images) * SPLIT_RATIO)
    train_files = images[:split_idx]
    test_files = images[split_idx:]

    for f in train_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(OUTPUT_DIR, "Training", cls, f))
    for f in test_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(OUTPUT_DIR, "Testing", cls, f))

print("✅ Dataset split complete!")

# =========================
# 3. DATA PIPELINE
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(root=os.path.join(OUTPUT_DIR, "Training"), transform=transform)
val_dataset   = datasets.ImageFolder(root=os.path.join(OUTPUT_DIR, "Testing"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# 4. MODEL
# =========================
model = models.resnet18(pretrained=True)

# Freeze backbone (optional)
for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)  # binary classification
model = model.to(DEVICE)

# =========================
# 5. LOSS & OPTIMIZER
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LR)

# =========================
# 6. TRAIN & VALIDATE
# =========================
def validate():
    model.eval()
    corrects = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data)
    acc = corrects.double() / len(val_dataset)
    print(f"Validation Acc: {acc:.4f}")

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
# 7. RUN
# =========================
if __name__ == "__main__":
    train_model()
    torch.save(model.state_dict(), "mri_classifier.pth")
    print("✅ Training complete. Model saved as mri_classifier.pth")


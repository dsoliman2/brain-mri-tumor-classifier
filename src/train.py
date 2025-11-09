import os
import random
import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import cv2

# ============================
# 1️  SETUP
# # Kaggle dataset: "Brain MRI Images for Brain Tumor Detection" by Navoneel Chakrabarty
# # Link: https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "brain_tumor_dataset")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_split")
CLASSES = ["yes", "no"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"⚙ Using device: {device}")

# ============================
# 2  DATA SPLITTING
# ============================
if not os.path.exists(os.path.join(OUTPUT_DIR, "Training")):
    print("🔹 Splitting dataset...")
    for split in ["Training", "Testing"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

    for cls in CLASSES:
        src = os.path.join(DATA_DIR, cls)
        imgs = os.listdir(src)
        random.shuffle(imgs)
        split_idx = int(len(imgs) * SPLIT_RATIO)
        train_files, test_files = imgs[:split_idx], imgs[split_idx:]

        for f in train_files:
            shutil.copy(os.path.join(src, f), os.path.join(OUTPUT_DIR, "Training", cls, f))
        for f in test_files:
            shutil.copy(os.path.join(src, f), os.path.join(OUTPUT_DIR, "Testing", cls, f))

    print("✅ Dataset split complete!")
else:
    print("✅ Dataset already split — skipping...")

# ============================
# 3️  DATA LOADERS
# ============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_dir = os.path.join(OUTPUT_DIR, "Training")
test_dir = os.path.join(OUTPUT_DIR, "Testing")

train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

print(f"📊 Training samples: {len(train_dataset)} | Testing samples: {len(test_dataset)}")

# ============================
# 4️  MODEL SETUP
# ============================
model = models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ============================
# 5️ TRAINING
# ============================
num_epochs = 3
train_acc_list, val_acc_list = [], []

for epoch in range(num_epochs):
    model.train()
    correct, total = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_acc = correct / total

    # Validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = correct / total

    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)

    print(f"Epoch {epoch+1}/{num_epochs} - Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

print("✅ Training complete!")
torch.save(model.state_dict(), "mri_classifier.pth")
print("💾 Model saved as mri_classifier.pth")

# ============================
# 6️  ACCURACY PLOT
# ============================
plt.plot(range(1, num_epochs + 1), train_acc_list, label='Train Accuracy')
plt.plot(range(1, num_epochs + 1), val_acc_list, label='Validation Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.show()

# ============================
# 7️  GRAD-CAM VISUALIZATION
# ============================

def generate_gradcam(model, image_tensor, target_layer):
    grads = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        grads.append(grad_out[0].detach())

    def forward_hook(module, input, output):
        activations.append(output.detach())

    handle_fw = target_layer.register_forward_hook(forward_hook)
    handle_bw = target_layer.register_backward_hook(backward_hook)

    model.eval()
    output = model(image_tensor)
    class_idx = output.argmax(dim=1).item()

    model.zero_grad()
    output[0, class_idx].backward()

    grads_val = grads[0].mean(dim=[2, 3], keepdim=True)
    cam = (activations[0] * grads_val).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min())
    cam = cv2.resize(cam, (224, 224))

    handle_fw.remove()
    handle_bw.remove()

    return cam, class_idx

# Choose one image from test set
test_iter = iter(test_loader)
images, labels = next(test_iter)
image_tensor = images[0].unsqueeze(0).to(device)

cam, class_idx = generate_gradcam(model, image_tensor, model.layer4[1].conv2)

# Convert tensor to numpy image
image_np = images[0].permute(1, 2, 0).numpy()
image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min())

# Overlay heatmap
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
overlay = np.float32(heatmap) / 255 + np.float32(image_np)
overlay = overlay / overlay.max()

plt.figure(figsize=(10, 4))
plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(image_np)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Grad-CAM Heatmap")
plt.imshow(cam, cmap="jet")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title(f"Overlay (Pred: {CLASSES[class_idx]})")
plt.imshow(overlay)
plt.axis("off")
plt.show()


# Save Grad-CAM Output Image
plt.figure(figsize=(10, 4))
plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(image_np)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Grad-CAM Heatmap")
plt.imshow(cam, cmap="jet")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title(f"Overlay (Pred: {CLASSES[class_idx]})")
plt.imshow(overlay)
plt.axis("off")

plt.savefig("results/gradcam_example.png", bbox_inches='tight')
print("✅ Saved Grad-CAM to results/gradcam_example.png")

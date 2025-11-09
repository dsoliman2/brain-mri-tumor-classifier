import os
import random
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------------------------
# CONFIG
# -------------------------
DATA_DIR = "data"          #Dataset with yes and no
OUTPUT_DIR = "data_split"  # Will create Training/Testing here
SPLIT_RATIO = 0.8
BATCH_SIZE = 16
IMG_SIZE = 224
EPOCHS = 3
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["yes", "no"]

train_acc_history = []
val_acc_history = []

# -------------------------
# SPLIT DATASET
# -------------------------
print("🔹 Splitting dataset...")
for split in ["Training", "Testing"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

for cls in CLASSES:
    images = os.listdir(os.path.join(DATA_DIR, cls))
    random.shuffle(images)
    split_idx = int(len(images) * SPLIT_RATIO)
    train_files = images[:split_idx]
    test_files = images[split_idx:]

    for f in train_files:
        shutil.copy(os.path.join(DATA_DIR, cls, f), os.path.join(OUTPUT_DIR, "Training", cls, f))
    for f in test_files:
        shutil.copy(os.path.join(DATA_DIR, cls, f), os.path.join(OUTPUT_DIR, "Testing", cls, f))
print("✅ Dataset split complete!")

# -------------------------
# DATA PIPELINE
# -------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_dataset = datasets.ImageFolder(os.path.join(OUTPUT_DIR, "Training"), transform=transform)
val_dataset   = datasets.ImageFolder(os.path.join(OUTPUT_DIR, "Testing"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# -------------------------
# MODEL
# -------------------------
model = models.resnet18(pretrained=True)
for param in model.parameters():
    param.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LR)

# -------------------------
# TRAIN & VALIDATE
# -------------------------
def train():
    for epoch in range(EPOCHS):
        model.train()
        running_corrects = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            running_corrects += torch.sum(torch.argmax(outputs,1) == y)
        train_acc = running_corrects.double() / len(train_dataset)
        train_acc_history.append(train_acc.item())

        model.eval()
        corrects = 0
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val, y_val = x_val.to(DEVICE), y_val.to(DEVICE)
                preds = torch.argmax(model(x_val),1)
                corrects += torch.sum(preds == y_val)
        val_acc = corrects.double() / len(val_dataset)
        val_acc_history.append(val_acc.item())

        print(f"Epoch {epoch+1}/{EPOCHS} - Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

# -------------------------
# INFERENCE
# -------------------------
def predict_image(image_path):
    model.eval()
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(x)
        pred = torch.argmax(outputs, 1).item()
        conf = torch.softmax(outputs,1)[0,pred].item()
    print(f"Prediction: {CLASSES[pred]} (Confidence: {conf:.2f})")
    return pred

# -------------------------
# SAFE GRAD-CAM
# -------------------------
def grad_cam_safe(image_path, save_path=None):
    model.eval()
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)

    target_layer = model.layer4[1].conv2
    fmap, grads = [], []

    def forward_hook(m, i, o): fmap.append(o)
    def backward_hook(m, gi, go): grads.append(go[0])

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    outputs = model(x)
    pred_class = outputs.argmax(1)
    score = outputs[0, pred_class]
    model.zero_grad()
    score.backward()

    if len(fmap) == 0 or len(grads) == 0:
        print("⚠ Grad-CAM failed: hooks did not capture features. Skipping this image.")
        handle_f.remove()
        handle_b.remove()
        return

    grads_np = grads[0].cpu().data.numpy()[0]
    fmap_np = fmap[0].cpu().data.numpy()[0]

    weights = np.mean(grads_np, axis=(1,2))
    cam = np.zeros(fmap_np.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * fmap_np[i]

    cam = np.maximum(cam,0)
    cam = cam - np.min(cam)
    cam = cam / (np.max(cam)+1e-8)
    cam = np.uint8(cam*255)
    cam = np.uint8(Image.fromarray(cam).resize(img.size, Image.BILINEAR))

    heatmap = plt.cm.jet(cam)[:,:,:3]*255
    overlay = np.array(img)*0.5 + heatmap*0.5
    overlay = overlay.astype(np.uint8)

    plt.imshow(overlay)
    plt.axis("off")
    plt.title(f"Predicted: {CLASSES[pred_class.item()]}")
    plt.show()

    if save_path:
        Image.fromarray(overlay).save(save_path)
        print(f"✅ Heatmap saved to {save_path}")

    handle_f.remove()
    handle_b.remove()

# -------------------------
# PLOT ACCURACY
# -------------------------
def plot_accuracy():
    plt.plot(range(1,EPOCHS+1), train_acc_history, label="Train Acc")
    plt.plot(range(1,EPOCHS+1), val_acc_history, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.show()

# -------------------------
# VISUALIZE TEST SAMPLES
# -------------------------
def visualize_test_samples_safe(n_samples=4, save_dir="heatmaps"):
    os.makedirs(save_dir, exist_ok=True)
    test_images = []
    for cls in CLASSES:
        cls_dir = os.path.join(OUTPUT_DIR, "Testing", cls)
        test_images += [os.path.join(cls_dir,f) for f in os.listdir(cls_dir)]
    random.shuffle(test_images)
    test_images = test_images[:n_samples]

    for i, img_path in enumerate(test_images):
        predict_image(img_path)
        save_path = os.path.join(save_dir, f"heatmap_{i+1}_{os.path.basename(img_path)}")
        grad_cam_safe(img_path, save_path)

# -------------------------
# BATCH PREDICT CSV
# -------------------------
def batch_predict_csv(output_csv="test_predictions.csv"):
    print("🔹 Running batch predictions on all test images...")
    results = []
    for cls in CLASSES:
        cls_dir = os.path.join(OUTPUT_DIR, "Testing", cls)
        for img_name in os.listdir(cls_dir):
            img_path = os.path.join(cls_dir, img_name)
            model.eval()
            img = Image.open(img_path).convert("RGB")
            x = transform(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = model(x)
                pred = torch.argmax(outputs, 1).item()
                conf = torch.softmax(outputs,1)[0,pred].item()
            results.append({
                "image": img_name,
                "true_class": cls,
                "predicted_class": CLASSES[pred],
                "confidence": round(conf, 4)
            })
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"✅ Predictions saved to {output_csv}")

# -------------------------
# MAIN
# -------------------------
if __name__=="__main__":
    train()
    torch.save(model.state_dict(), "mri_classifier.pth")
    print("✅ Model saved as mri_classifier.pth")

    plot_accuracy()
    visualize_test_samples_safe(n_samples=4)
    batch_predict_csv("mri_test_predictions.csv")


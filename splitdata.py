import os
import shutil
import random

# Paths
DATA_DIR = "data"
OUTPUT_DIR = "data_split"
SPLIT_RATIO = 0.8  # 80% train, 20% val

# Classes
classes = ["yes", "no"]

# Create train/val folders
for split in ["Training", "Testing"]:
    for cls in classes:
        split_path = os.path.join(OUTPUT_DIR, split, cls)
        os.makedirs(split_path, exist_ok=True)

# Split images
for cls in classes:
    src_dir = os.path.join(DATA_DIR, cls)
    images = os.listdir(src_dir)
    random.shuffle(images)

    split_idx = int(len(images) * SPLIT_RATIO)
    train_files = images[:split_idx]
    test_files = images[split_idx:]

    # Move into Training/
    for f in train_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(OUTPUT_DIR, "Training", cls, f))

    # Move into Testing/
    for f in test_files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(OUTPUT_DIR, "Testing", cls, f))

print("✅ Dataset split complete! New structure in:", OUTPUT_DIR)

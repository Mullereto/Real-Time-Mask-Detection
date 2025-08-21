import os
import shutil
import random

# paths
IMG_DIR = "images"
ANN_DIR = "annotations"

TRAIN_IMG_DIR = "dataset/images/train"
VAL_IMG_DIR = "dataset/images/val"
TRAIN_ANN_DIR = "dataset/annotations/train"
VAL_ANN_DIR = "dataset/annotations/val"

# make dirs
for d in [TRAIN_IMG_DIR, VAL_IMG_DIR, TRAIN_ANN_DIR, VAL_ANN_DIR]:
    os.makedirs(d, exist_ok=True)

# get all files
images = [f for f in os.listdir(IMG_DIR) if f.endswith(".jpg") or f.endswith(".png")]
random.shuffle(images)

# split ratio
val_split = 0.2
split_idx = int(len(images) * (1 - val_split))
train_files, val_files = images[:split_idx], images[split_idx:]

def move_files(file_list, img_dst, ann_dst):
    for img_file in file_list:
        ann_file = img_file.rsplit(".", 1)[0] + ".xml"
        shutil.copy(os.path.join(IMG_DIR, img_file), os.path.join(img_dst, img_file))
        shutil.copy(os.path.join(ANN_DIR, ann_file), os.path.join(ann_dst, ann_file))

# move
move_files(train_files, TRAIN_IMG_DIR, TRAIN_ANN_DIR)
move_files(val_files, VAL_IMG_DIR, VAL_ANN_DIR)

print(f"Train set: {len(train_files)} images")
print(f"Val set: {len(val_files)} images")

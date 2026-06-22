import os
import shutil
import random


SOURCE_DIR = "training_data/EuroSAT_MS"
OUTPUT_DIR = "dataset_new"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

classes = os.listdir(SOURCE_DIR)

for cls in classes:

    src = os.path.join(SOURCE_DIR, cls)

    images = [
        f for f in os.listdir(src)
        if f.lower().endswith(".jpg")
    ]

    random.shuffle(images)

    train_end = int(len(images) * TRAIN_RATIO)
    val_end = int(len(images) * (TRAIN_RATIO + VAL_RATIO))

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():

        dst_dir = os.path.join(
            OUTPUT_DIR,
            split,
            cls
        )

        os.makedirs(
            dst_dir,
            exist_ok=True
        )

        for file in files:

            shutil.copy2(
                os.path.join(src, file),
                os.path.join(dst_dir, file)
            )

print("Dataset Split Complete")
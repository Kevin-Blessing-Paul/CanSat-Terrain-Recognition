import tensorflow as tf
import numpy as np
import tifffile as tifi
from pathlib import Path
import os

CLASS_NAMES = [
    'AnnualCrop',
    'Forest',
    'HerbaceousVegetation',
    'Highway',
    'Industrial',
    'Pasture',
    'PermanentCrop',
    'Residential',
    'River',
    'SeaLake'
]

IMG_HEIGHT = 224
IMG_WIDTH = 224

def load_and_decode_tif(file_path):

    if hasattr(file_path, 'numpy'):
        file_path = file_path.numpy().decode('utf-8')

    img_raw = tifi.imread(file_path)

    if img_raw.shape[0] == 13:
        img_raw = np.transpose(img_raw,(1,2,0))

    rgb_img = img_raw[:,:, [3,2,1]].astype(np.float32)

    rgb_img = np.clip(
        rgb_img,
        0,
        4000
    ) / 4000.0 * 255.0

    return rgb_img

def process_path(file_path):

    parts = tf.strings.split(file_path, os.path.sep)

    class_folder = parts[-2]

    label = tf.argmax(
        tf.cast(
            class_folder == CLASS_NAMES,
            tf.int32
        )
    )

    img = tf.py_function(
        load_and_decode_tif,
        [file_path],
        tf.float32
    )

    img.set_shape([None,None,3])

    img = tf.image.resize(
        img,
        [IMG_HEIGHT,IMG_WIDTH]
    )

    return img,label

DATASET_PATH = r"C:\Users\Kevin\CanSat_AI\training_data\EuroSAT_MS"

all_files = []

for p in Path(DATASET_PATH).rglob("*.tif"):
    all_files.append(str(p))

all_files.sort()

split_idx = int(len(all_files)*0.8)

test_files = all_files[split_idx:]

test_ds = tf.data.Dataset.from_tensor_slices(
    test_files
)

test_ds = test_ds.map(
    process_path,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(32)

model = tf.keras.models.load_model(
    "../models/terrain_model.keras"
)

loss, acc = model.evaluate(test_ds)

print("\nTEST ACCURACY =", acc)
print("TEST LOSS =", loss)
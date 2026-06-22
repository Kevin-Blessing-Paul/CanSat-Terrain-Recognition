import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import Model
from pathlib import Path
import os

# --- 1. CONFIGURATION ---
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 5  # Keep it short to prevent overfitting on other classes

EURO_CLASSES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]

NWPU_TO_EURO_MAP = {
    'meadow': 'HerbaceousVegetation',
    'farmland': 'AnnualCrop',
    'industrial_area': 'Industrial',
    'river': 'River',
    'forest': 'Forest',
    'dense_residential': 'Residential',
    'medium_residential': 'Residential',
    'parking_lot': 'Industrial' 
}

def load_and_preprocess_image(file_path, label):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    return img / 255.0, label

def build_nwpu_dataset(split_dir, batch_size):
    base_path = Path(split_dir).resolve()
    file_paths = []
    labels = []
    
    for nwpu_folder, euro_class_name in NWPU_TO_EURO_MAP.items():
        folder_path = base_path / nwpu_folder
        if folder_path.exists():
            target_index = EURO_CLASSES.index(euro_class_name)
            found_images = [str(p) for p in folder_path.glob("*") if p.suffix.lower() in {'.jpg', '.jpeg'}]
            file_paths.extend(found_images)
            labels.extend([target_index] * len(found_images))
            
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if "train" in str(split_dir).lower():
        ds = ds.shuffle(buffer_size=len(file_paths), reshuffle_each_iteration=True)
        
    ds = ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds

# --- 2. PIPELINES ---
TRAIN_DIR = r"C:\Users\Kevin\CanSat_AI\new_testData\Dataset\train\train"
TEST_DIR = r"C:\Users\Kevin\CanSat_AI\new_testData\Dataset\test\test"

train_ds = build_nwpu_dataset(TRAIN_DIR, BATCH_SIZE)
val_ds = build_nwpu_dataset(TEST_DIR, BATCH_SIZE)

# --- 3. LOAD THE CURRENT MODEL ---
MODEL_PATH = "../models/terrain_model.keras"
print(f"\nLoading model from: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

# --- 4. FULLY UNFREEZE THE MODEL FOR DEEP FINE-TUNING ---
print("Unfreezing the entire network for fine feature adjustment...")
model.trainable = True

# We keep BatchNormalization frozen to prevent the global stats from collapsing
for layer in model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
    elif hasattr(layer, 'layers'):
        for sub_layer in layer.layers:
            if isinstance(sub_layer, layers.BatchNormalization):
                sub_layer.trainable = False

# --- 5. COMPILE WITH A MICROSCOPIC LEARNING RATE ---
# Using 5e-6 ensures the weights change incredibly slowly, preventing catastrophic forgetting
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# --- 6. AGGRESSIVE CLASS WEIGHTS ---
river_idx = EURO_CLASSES.index('River')
class_weights = {i: 1.0 for i in range(len(EURO_CLASSES))}
class_weights[river_idx] = 10.0  # Force the deeper layers to prioritize water textures

print(f"Applying deep river boosting matrix. River Index {river_idx} weight multiplier set to 10.0")

# --- 7. RUN DEEP TARGETED ADJUSTMENT ---
model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=EPOCHS, 
    class_weight=class_weights
)

# --- 8. SAVE RE-BALANCED WEIGHTS ---
model.save(MODEL_PATH)
print("\nDeep river blindspot correction complete! Updated model saved back to disk.")
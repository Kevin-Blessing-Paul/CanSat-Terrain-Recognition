import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import Model
from pathlib import Path
import os

# --- 1. CONFIGURATION ---
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 10

EURO_CLASSES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]

# NWPU Subfolder Mapping Configuration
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
    """Loads and normalizes images while explicitly preserving the target labels"""
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    return img / 255.0, label  # FIXED: Now safely returning both inputs and targets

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
            print(f"[{nwpu_folder}] mapped to [{euro_class_name}] (Index {target_index}): Added {len(found_images)} images.")
            
    if not file_paths:
        raise FileNotFoundError(f"No matching images found inside {split_dir}")
        
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if "train" in str(split_dir).lower():
        ds = ds.shuffle(buffer_size=len(file_paths), reshuffle_each_iteration=True)
        
    ds = ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds

# --- 2. PREPARE PIPELINES ---
TRAIN_DIR = r"C:\Users\Kevin\CanSat_AI\new_testData\Dataset\train\train"
TEST_DIR = r"C:\Users\Kevin\CanSat_AI\new_testData\Dataset\test\test"

print("--- Building Training Flow ---")
train_ds = build_nwpu_dataset(TRAIN_DIR, BATCH_SIZE)
print("\n--- Building Validation Flow ---")
val_ds = build_nwpu_dataset(TEST_DIR, BATCH_SIZE)

# --- 3. LOAD THE MODEL DIRECTLY ---
MODEL_PATH = "../models/terrain_model.keras"
print(f"\nLoading model directly from: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Could not find model file at {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

# --- 4. LOCK DOWN BATCH NORMALIZATION STATS FOR CROSS-DOMAIN STABILITY ---
for layer in model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
    elif hasattr(layer, 'layers'):
        for sub_layer in layer.layers:
            if isinstance(sub_layer, layers.BatchNormalization):
                sub_layer.trainable = False

# --- 5. RE-COMPILE WITH AN OPTIMIZED AERIAL STEP SCHEDULE ---
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=3e-5,  # Safe, precise learning rate
    decay_steps=len(train_ds) * EPOCHS
)

model.compile(
    optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# --- 6. RUN AERIAL FINE-TUNING LOOP ---
print("\nRunning Direct Fine-Tuning Loop...")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# --- 7. SAVE UPDATED MODEL ---
model.save(MODEL_PATH)
print("\nMulti-domain Drone model updated and saved successfully back to disk!")
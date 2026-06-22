import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV3Small
from pathlib import Path
import os
import random
import numpy as np
import tifffile as tifi  # Specialized geospatial decoder

# --- CONFIGURATION HYPERPARAMETERS ---
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 15

# Your 10 classes in exact alphabetical order matching your folder names
CLASS_NAMES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]
print("Target Classes:", CLASS_NAMES)

def load_and_decode_tif(file_path):
    """
    Decodes 13-channel satellite multi-spectral TIF data using tifffile.
    Extracts the native Red, Green, and Blue channels for MobileNetV3.
    """
    if hasattr(file_path, 'numpy'):
        file_path = file_path.numpy().decode('utf-8')
    elif isinstance(file_path, bytes):
        file_path = file_path.decode('utf-8')
        
    # Read the raw 13-band array [Channels, Height, Width] or [Height, Width, Channels]
    img_raw = tifi.imread(file_path)
    
    # EuroSAT MS shape is typically (13, 64, 64). Let's ensure it's in channels-last layout if needed
    if img_raw.shape[0] == 13:
        img_raw = np.transpose(img_raw, (1, 2, 0))
        
    # Extract Sentinel-2 RGB Bands: Band 4 (Red=Idx 3), Band 3 (Green=Idx 2), Band 2 (Blue=Idx 1)
    rgb_img = img_raw[:, :, [3, 2, 1]].astype(np.float32)
    
    # Satellite data uses 16-bit integers (values up to 4000+). 
    # Clip and normalize down to a standard 0-255 scale for MobileNet
    rgb_img = np.clip(rgb_img, 0, 4000) / 4000.0 * 255.0
    
    return rgb_img

def process_path(file_path):
    """
    Processes file paths dynamically, using tf.py_function to cleanly
    bridge tifffile multi-band extraction into the TensorFlow pipeline graph.
    """
    # Extract label index from the folder name
    parts = tf.strings.split(file_path, os.path.sep)
    class_folder = parts[-2]
    label = tf.argmax(tf.cast(class_folder == CLASS_NAMES, tf.int32))
    
    # Read the geospatial TIFF safely via our custom Python function
    img = tf.py_function(load_and_decode_tif, [file_path], tf.float32)
    
    # Re-apply structural shapes dropped during the py_function wrapper step
    img.set_shape([None, None, 3])
    
    # Resize up to the dimension requirements of MobileNetV3
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    
    return img, label

def build_split_datasets(data_dir, batch_size, split_ratio=0.8):
    """
    Scans EuroSAT_MS directly, collects all TIF files, splits them 80/20,
    and returns optimized training and validation streaming datasets.
    """
    base_path = Path(data_dir).resolve()
    print(f"\nScanning directory: {base_path}")
    
    if not base_path.exists():
        raise ValueError(f"CRITICAL ERROR: The path '{base_path}' does not exist on your machine.")
        
    valid_extensions = {'.tif', '.tiff'}
    all_file_paths = []
    
    for p in base_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in valid_extensions:
            all_file_paths.append(str(p))
            
    total_files = len(all_file_paths)
    print(f"Total TIF images discovered inside directory: {total_files}")
    
    if total_files == 0:
        raise ValueError(f"CRITICAL: Zero target image files discovered in {base_path}")

    # Shuffle the file list explicitly before splitting
    random.seed(42)
    random.shuffle(all_file_paths)
    
    # Calculate split index (80% train, 20% validation)
    split_idx = int(total_files * split_ratio)
    train_paths = all_file_paths[:split_idx]
    val_paths = all_file_paths[split_idx:]
    
    print(f"Allocating {len(train_paths)} images for Training.")
    print(f"Allocating {len(val_paths)} images for Validation.")

    # Create the TensorFlow datasets from the path slices
    train_list_ds = tf.data.Dataset.from_tensor_slices(train_paths)
    val_list_ds = tf.data.Dataset.from_tensor_slices(val_paths)
    
    # Reshuffle training paths each epoch
    train_list_ds = train_list_ds.shuffle(buffer_size=len(train_paths), reshuffle_each_iteration=True)
    
    # Map decoding functions
    train_ds = train_list_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_list_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Batch and prefetch
    train_ds = train_ds.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_ds, val_ds

# --- 1. BUILD DATA PIPELINES VIA THE VERIFIED PATH ---
DATASET_PATH = r"C:\Users\Kevin\CanSat_AI\training_data\EuroSAT_MS"
train_ds, val_ds = build_split_datasets(DATASET_PATH, BATCH_SIZE, split_ratio=0.8)

# --- 2. DEEP LEARNING ARCHITECTURE (MobileNetV3) ---
base_model = MobileNetV3Small(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))

# MobileNetV3 internal scaling preprocess layer
x = tf.keras.applications.mobilenet_v3.preprocess_input(inputs)
x = base_model(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

model = Model(inputs, outputs)

# --- 3. MODEL COMPILATION ---
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# --- 4. EXECUTE TRAINING LOOP ---
print("\nStarting Training Sequence...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# --- 5. EXPORT TRAINED WEIGHTS ---
os.makedirs("../models", exist_ok=True)
model.save("../models/terrain_model.keras")
print("\nTraining Complete! Model saved to '../models/terrain_model.keras'")
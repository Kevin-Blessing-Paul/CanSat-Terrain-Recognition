import tensorflow as tf
from pathlib import Path
import os
import numpy as np

# --- 1. MODEL'S NATIVE CONFIGURATION ---
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32

EURO_CLASSES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]

def map_rsscn_folder_to_euro_index(folder_name):
    """
    Maps RSSCN7 class folder names to the exact index positions 
    the EuroSAT-trained model expects.
    """
    folder_mapping = {
        'agrass': 'HerbaceousVegetation',
        'bfield': 'AnnualCrop',
        'cindustry': 'Industrial',
        'driverlake': 'River',
        'eforest': 'Forest',
        'fresident': 'Residential',
        'gparking': 'Industrial'
    }
    cleaned_name = folder_name.lower().strip()
    return EURO_CLASSES.index(folder_mapping[cleaned_name]) if cleaned_name in folder_mapping else -1

def decode_and_resize_jpg(file_path):
    """
    Decodes standard JPG images cleanly using native TensorFlow operations.
    """
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    return img

def process_cross_path(file_path):
    # Extract the class folder name from the path layout
    parts = tf.strings.split(file_path, os.path.sep)
    rsscn_folder = parts[-2]
    
    def get_mapped_label(folder_tensor):
        folder_str = folder_tensor.numpy().decode('utf-8')
        return np.int32(map_rsscn_folder_to_euro_index(folder_str))
        
    label = tf.py_function(get_mapped_label, [rsscn_folder], tf.int32)
    label.set_shape([])

    # Decode standard JPG image
    img = decode_and_resize_jpg(file_path)
    
    return img, label

def build_cross_dataset(data_dir, batch_size):
    base_path = Path(data_dir).resolve()
    print(f"\nTarget Path Resolution: {base_path}")
    
    if not base_path.exists():
        print(f"CRITICAL ERROR: The path '{base_path}' does not exist.")
        return None
        
    # Scan recursively for JPG files matching your new directory structure
    valid_extensions = {'.jpg', '.jpeg'}
    all_file_paths = [
        str(p) for p in base_path.rglob("*") 
        if p.is_file() and p.suffix.lower() in valid_extensions
    ]
        
    print(f"Discovered {len(all_file_paths)} raw JPG images.")
    if len(all_file_paths) == 0:
        print("CRITICAL ERROR: Zero images found. Check if the subfolders contain actual images.")
        return None
        
    # Filter and map labels
    valid_paths = []
    for p in all_file_paths:
        folder_name = Path(p).parent.name
        if map_rsscn_folder_to_euro_index(folder_name) != -1:
            valid_paths.append(p)
            
    print(f"Successfully mapped {len(valid_paths)} images to EuroSAT classes.")
    if len(valid_paths) == 0:
        print("CRITICAL ERROR: Mapped count is 0. Check your folder names inside rsscn7-master.")
        return None
        
    list_ds = tf.data.Dataset.from_tensor_slices(tf.constant(valid_paths, dtype=tf.string))
    ds = list_ds.map(process_cross_path, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds

# --- 3. EXECUTE INTEGRATION TEST ---
# Updated path pointing directly into your nested Testing_data structure
TEST_DATA_PATH = r"C:\Users\Kevin\CanSat_AI\Testing_data\rsscn7-master" 

val_ds = build_cross_dataset(TEST_DATA_PATH, BATCH_SIZE)

if val_ds is not None:
    MODEL_PATH = "../models/terrain_model.keras"
    print(f"\nLoading EuroSAT-trained model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nEvaluating aligned metrics across datasets...")
    loss, accuracy = model.evaluate(val_ds)

    print("\n" + "="*50)
    print(f" ALIGNED RSSCN7 ACCURACY: {accuracy * 100:.2f}%")
    print(f" ALIGNED RSSCN7 LOSS:     {loss:.4f}")
    print("="*50)
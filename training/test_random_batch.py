import tensorflow as tf
import numpy as np
import os
import random
from pathlib import Path

# --- CONFIGURATION ---
IMG_HEIGHT = 224
IMG_WIDTH = 224
SAMPLES_PER_CLASS = 100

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

def preprocess_image(file_path):
    """Loads and scales a single image for the model"""
    img = tf.io.read_file(str(file_path))
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = img / 255.0
    return tf.expand_dims(img, 0) # Create batch dimension (1, 224, 224, 3)

def run_batch_test(test_dir, model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
        
    print("Loading multi-domain terrain model...")
    model = tf.keras.models.load_model(model_path)
    
    base_path = Path(test_dir).resolve()
    print(f"Scanning target directory: {base_path}\n")
    
    total_tested = 0
    total_correct = 0
    class_performance = {}

    # Seed for reproducibility, change or remove to get completely different random sets
    random.seed(None) 

    for nwpu_folder, expected_euro_class in NWPU_TO_EURO_MAP.items():
        folder_path = base_path / nwpu_folder
        if not folder_path.exists():
            continue
            
        # Gather all images in this specific category subfolder
        all_images = [p for p in folder_path.glob("*") if p.suffix.lower() in {'.jpg', '.jpeg'}]
        if not all_images:
            print(f"⚠️ No images found in folder: {nwpu_folder}")
            continue
            
        # Pick 10 random images safely
        sample_size = min(SAMPLES_PER_CLASS, len(all_images))
        sampled_images = random.sample(all_images, sample_size)
        
        print(f"Testing {sample_size} random images from [{nwpu_folder}] (Expecting: {expected_euro_class})...")
        
        class_correct = 0
        for img_path in sampled_images:
            # Process and predict
            img_tensor = preprocess_image(img_path)
            predictions = model.predict(img_tensor, verbose=0)
            
            predicted_idx = np.argmax(predictions[0])
            predicted_class_name = EURO_CLASSES[predicted_idx]
            
            if predicted_class_name == expected_euro_class:
                class_correct += 1
                total_correct += 1
            total_tested += 1
            
        class_performance[nwpu_folder] = (class_correct, sample_size)
        print(f"   ↳ Result: {class_correct}/{sample_size} correct.\n")

    # --- PRINT FINAL REPORT CARD ---
    print("\n" + "="*50)
    print("         CANSAT MODEL EVALUATION REPORT")
    print("="*50)
    print(f"{'NWPU Category':<22} | {'Matches':<10} | {'Accuracy':<10}")
    print("-"*50)
    
    for folder, (correct, total) in class_performance.items():
        acc = (correct / total) * 100
        print(f"{folder:<22} | {correct:>2}/{total:<2}       | {acc:.1f}%")
        
    print("-"*50)
    final_accuracy = (total_correct / total_tested) * 100 if total_tested > 0 else 0
    print(f"TOTAL EVALUATED: {total_tested}")
    print(f"OVERALL ACCURACY: {final_accuracy:.2f}%")
    print("="*50)

if __name__ == "__main__":
    # Pointing directly to your nested double-test folder structure
    TEST_DATA_DIR = r"C:\Users\Kevin\CanSat_AI\new_testData\Dataset\test\test"
    MODEL_FILE = "../models/terrain_model.keras"
    
    run_batch_test(TEST_DATA_DIR, MODEL_FILE)
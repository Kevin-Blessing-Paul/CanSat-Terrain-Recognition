import tensorflow as tf
import os

# 1. Define configuration constants
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
DATASET_DIR = "path/to/your/tif_images_folder"  # <-- Change to your absolute directory path

def parse_tif_element(file_path):
    """
    Reads the raw TIF file from disk, decodes it, normalizes, and resizes it.
    """
    # Load the raw file as a string (bytes tensor)
    img = tf.io.read_file(file_path)
    
    # Decode the TIFF format natively into an image tensor (forces 3 channels - RGB)
    img = tf.io.decode_tiff(img, channels=3)
    
    # Convert to float32 datatype for model compatibility
    img = tf.image.convert_image_dtype(img, tf.float32)
    
    # Resize to the input dimensions required by your neural network
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    
    # NOTE: tf.image.convert_image_dtype automatically scales 8-bit TIFs to [0, 1].
    # If your TIFs are 16-bit satellite imagery, uncomment the manual scaling line below:
    # img = img / 65535.0 
    
    return img

def load_dataset(data_dir, batch_size):
    """
    Creates a highly optimized tf.data pipeline for 27,000 TIF images.
    """
    # Create a list of all matching TIF file paths
    # Matches both lowercase .tif and uppercase .TIF
    pattern = os.path.join(data_dir, "*.[tT][iI][fF]*")
    list_ds = tf.data.Dataset.list_files(pattern, shuffle=True)
    
    # Parallelize the image decoding across CPU cores
    image_ds = list_ds.map(parse_tif_element, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Batch, cache, and prefetch data to avoid CPU/GPU bottlenecks
    dataset = image_ds.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset

# 2. Instantiate your dataset pipeline
try:
    train_dataset = load_dataset(DATASET_DIR, BATCH_SIZE)
    print(f"Pipeline successfully initialized. Ready to feed into model.")
except Exception as e:
    print(f"Error initializing pipeline: {e}")
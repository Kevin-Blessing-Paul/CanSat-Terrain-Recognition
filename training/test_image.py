import tensorflow as tf
import cv2
import numpy as np

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

model = tf.keras.models.load_model(
    "../models/terrain_model.keras"
)

img = cv2.imread("test.jpg")

img = cv2.resize(
    img,
    (224,224)
)

img = np.expand_dims(
    img,
    axis=0
)

prediction = model.predict(img)[0]

predicted_class = CLASS_NAMES[np.argmax(prediction)]

confidence = np.max(prediction)

print("\nPrediction:", predicted_class)
print("Confidence:", confidence)
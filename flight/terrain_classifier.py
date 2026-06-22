import cv2
import numpy as np
import tensorflow as tf

interpreter = tf.lite.Interpreter(
    model_path="../models/terrain_model.tflite"
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

labels = [
    "Grassland",
    "Bare_Soil",
    "Rocky",
    "Water",
    "Vegetation",
    "Urban"
]

def classify(frame):

    img = cv2.resize(
        frame,
        (224,224)
    )

    img = img.astype(np.float32)

    img = np.expand_dims(
        img,
        axis=0
    )

    interpreter.set_tensor(
        input_details[0]["index"],
        img
    )

    interpreter.invoke()

    output = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    idx = np.argmax(output)

    return labels[idx], float(output[idx])
import tensorflow as tf

model = tf.keras.models.load_model(
    "../models/terrain_model.keras"
)

converter = tf.lite.TFLiteConverter.from_keras_model(
    model
)

converter.optimizations = [
    tf.lite.Optimize.DEFAULT
]

tflite_model = converter.convert()

with open(
    "../models/terrain_model.tflite",
    "wb"
) as f:
    f.write(tflite_model)

print("TFLite Export Complete")
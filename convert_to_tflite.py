import tensorflow as tf

MODEL_PATH = "leaf_enhanced_model.h5"
TFLITE_PATH = "leaf_model.tflite"

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

print("Converting to TFLite (float32)...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

print("✔ Conversion complete!")
print("✔ Saved as:", TFLITE_PATH)

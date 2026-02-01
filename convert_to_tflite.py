# convert_to_tflite.py

import tensorflow as tf
import os

# --- Configuration ---
KERAS_MODEL_PATH = "mobile_face_embedding_model.h5"
TFLITE_MODEL_PATH = "mobile_face_embedding_model.tflite"

# --- 1. Load the Keras Model ---
print(f"--- Loading Keras Model from {KERAS_MODEL_PATH} ---")
try:
    model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    print("Keras model loaded successfully.")
    model.summary()
except Exception as e:
    print(f"Error loading Keras model: {e}")
    print("Please ensure 'train_model.py' has been run successfully and the model file exists.")
    exit()

# --- 2. Convert to TensorFlow Lite ---
print(f"\n--- Converting model to TensorFlow Lite and saving to {TFLITE_MODEL_PATH} ---")
try:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Apply default optimizations (e.g., quantization to float16 or int8 if compatible)
    # For smaller models and faster inference on mobile, especially important.
    # Default quantization attempts to quantize weights to float16.
    # For full integer quantization, you'd need a representative dataset.
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Convert the model
    tflite_model = converter.convert()

    # Save the TFLite model
    with open(TFLITE_MODEL_PATH, "wb") as f:
        f.write(tflite_model)

    print(f"Model successfully converted to TensorFlow Lite and saved at {TFLITE_MODEL_PATH}")
    print(f"Original Keras model size: {os.path.getsize(KERAS_MODEL_PATH) / (1024*1024):.2f} MB")
    print(f"TFLite model size: {os.path.getsize(TFLITE_MODEL_PATH) / (1024*1024):.2f} MB")

except Exception as e:
    print(f"Error converting model to TFLite: {e}")
    exit()


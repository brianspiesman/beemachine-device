#!/usr/bin/env python3
"""Convert EfficientNetV2 .h5 model to TFLite format.

Run this on your desktop where TensorFlow 2.10 is installed:
    python convert_to_tflite.py

Produces: classifier.tflite
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import numpy as np

H5_PATH = "EfficientNetV2S_300_fp32_2_8_2024.h5"
TFLITE_PATH = "classifier.tflite"
IMG_SIZE = 300

print(f"Loading model from {H5_PATH}...")
model = tf.keras.models.load_model(H5_PATH, compile=False)
model.summary()

# Verify it works before conversion
dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
out = model.predict(dummy, verbose=0)
print(f"Model output shape: {out.shape}, classes: {out.shape[-1]}")

print("Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = []  # Keep fp32 precision
tflite_model = converter.convert()

with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

size_mb = len(tflite_model) / (1024 * 1024)
print(f"Saved {TFLITE_PATH} ({size_mb:.1f} MB)")

# Verify the TFLite model produces the same output
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Input:  {input_details[0]['shape']} {input_details[0]['dtype']}")
print(f"Output: {output_details[0]['shape']} {output_details[0]['dtype']}")

interpreter.set_tensor(input_details[0]['index'], dummy)
interpreter.invoke()
tflite_out = interpreter.get_tensor(output_details[0]['index'])

diff = np.max(np.abs(out - tflite_out))
print(f"Max difference between Keras and TFLite output: {diff:.6f}")
print("Conversion complete!")

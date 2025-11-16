import tensorflow as tf
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

# ------------------------------
# SETTINGS
# ------------------------------
IMG_SIZE = 224
MODEL_PATH = "leaf_enhanced_model.h5"  # MobileNetV2 based enhanced model
LABELS_PATH = "labels.txt"

# Your image path (PUT YOUR PATH HERE)
IMAGE_PATH = r"C:\Users\ABHISHEK SHRIVASTAV\OneDrive\Desktop\project\dataset\Wheat__brown_rust\Brown_rust001.jpg"

# ------------------------------
# LOAD MODEL
# ------------------------------
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model Loaded Successfully!")

# ------------------------------
# LOAD LABELS
# ------------------------------
with open(LABELS_PATH, "r") as f:
    class_labels = f.read().splitlines()

# ------------------------------
# PREDICTION FUNCTION (NO %)
# ------------------------------
def predict_image(image_path):
    print("\nImage Path:", image_path)

    if not os.path.exists(image_path):
        print("❌ ERROR: File does not exist!")
        return

    img = cv2.imread(image_path)
    if img is None:
        print("❌ ERROR: Could not read image.")
        return

    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized.astype("float32") / 255.0
    img_input = np.expand_dims(img_norm, axis=0)

    preds = model.predict(img_input)
    class_id = np.argmax(preds)
    predicted_class = class_labels[class_id]

    print("\n🟢 Prediction Result")
    print("---------------------------")
    print("Predicted Class :", predicted_class)
    print("---------------------------")

    # Show image without %  
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(predicted_class)  # Only class name
    plt.axis("off")
    plt.show()

# ------------------------------
# RUN PREDICTION
# ------------------------------
predict_image(IMAGE_PATH)

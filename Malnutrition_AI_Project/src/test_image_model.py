import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ---------------------------------
# Project Path
# ---------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------
# Load Trained Model
# ---------------------------------
model_path = os.path.join(
    BASE_DIR,
    "models",
    "image_model.keras"
)

model = load_model(model_path)

# ---------------------------------
# Class Names
# ---------------------------------
class_names = [
    "Mild",
    "Moderate",
    "Normal",
    "Severe"
]

# ---------------------------------
# Test Image
# ---------------------------------
image_path = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_data",
    "Neonatal Anthropometric Image Dataset for Computer Vision–Based Growth Analysis Data",
    "Baby - 1",
    "IMG_20250826_123134.jpg"
)

# ---------------------------------
# Load Image
# ---------------------------------
img = image.load_img(image_path, target_size=(224, 224))

img_array = image.img_to_array(img)

img_array = img_array / 255.0

img_array = np.expand_dims(img_array, axis=0)

# ---------------------------------
# Prediction
# ---------------------------------
prediction = model.predict(img_array)

predicted_class = class_names[np.argmax(prediction)]

confidence = np.max(prediction) * 100

print("\n========== IMAGE PREDICTION ==========")
print("Prediction :", predicted_class)
print(f"Confidence : {confidence:.2f}%")
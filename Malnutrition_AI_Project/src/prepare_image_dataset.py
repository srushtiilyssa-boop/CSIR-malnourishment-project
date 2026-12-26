import os
import shutil
import pandas as pd

# ---------------------------------
# Project Path
# ---------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------
# Labels CSV
# ---------------------------------
labels_file = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_labels.csv"
)

df = pd.read_csv(labels_file)

# ---------------------------------
# Image Dataset Folder
# ---------------------------------
image_root = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_data",
    "Neonatal Anthropometric Image Dataset for Computer Vision–Based Growth Analysis Data"
)

# ---------------------------------
# Output Folder
# ---------------------------------
output_root = os.path.join(
    BASE_DIR,
    "dataset_images",
    "classified_images"
)

os.makedirs(output_root, exist_ok=True)

classes = ["Normal", "Mild", "Moderate", "Severe"]

for cls in classes:
    os.makedirs(os.path.join(output_root, cls), exist_ok=True)

# ---------------------------------
# Copy Images
# ---------------------------------
count = 0

for _, row in df.iterrows():

    baby_name = row["Name"].strip()
    label = row["Nutrition_Class"]

    baby_folder = os.path.join(image_root, baby_name)

    if not os.path.exists(baby_folder):
        print(f"Folder not found: {baby_name}")
        continue

    for file in os.listdir(baby_folder):

        if file.lower().endswith((".jpg", ".jpeg", ".png")):

            src = os.path.join(baby_folder, file)

            # Rename image so every filename is unique
            new_name = baby_name.replace(" ", "_") + "_" + file

            dst = os.path.join(output_root, label, new_name)

            shutil.copy(src, dst)

            count += 1

print("\n=================================")
print("Dataset preparation completed!")
print("=================================")
print(f"Total images copied: {count}")

print("\nOutput Folder:")
print(output_root)
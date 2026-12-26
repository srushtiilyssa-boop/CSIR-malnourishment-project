import pandas as pd
import os

# -------------------------
# Project Path
# -------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -------------------------
# CSV File Path
# -------------------------
csv_path = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_data",
    "Neonatal Anthropometric Image Dataset for Computer Vision–Based Growth Analysis Data",
    "neonatal_measurements.csv"
)

# -------------------------
# Read CSV
# -------------------------
df = pd.read_csv(csv_path)

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== FIRST 5 ROWS ==========")
print(df.head())
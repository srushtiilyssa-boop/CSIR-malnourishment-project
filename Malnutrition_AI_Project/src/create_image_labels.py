import pandas as pd
import os

# -------------------------
# Project Path
# -------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

csv_path = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_data",
    "Neonatal Anthropometric Image Dataset for Computer Vision–Based Growth Analysis Data",
    "neonatal_measurements.csv"
)

df = pd.read_csv(csv_path)

# -------------------------
# Clean Weight
# -------------------------
df["Weight"] = (
    df["Weight"]
    .str.replace("gm", "", regex=False)
    .astype(int)
)

# -------------------------
# Create Nutrition Labels
# -------------------------
def nutrition_class(weight):

    if weight < 1500:
        return "Severe"

    elif weight < 2500:
        return "Moderate"

    elif weight < 3000:
        return "Mild"

    else:
        return "Normal"

df["Nutrition_Class"] = df["Weight"].apply(nutrition_class)

print(df[["Name","Weight","Nutrition_Class"]].head(15))

# -------------------------
# Save New Dataset
# -------------------------
output = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_labels.csv"
)

df.to_csv(output,index=False)

print("\n✅ Labels Created Successfully")
print(output)
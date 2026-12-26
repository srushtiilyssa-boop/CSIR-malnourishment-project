import pandas as pd
import os
import matplotlib.pyplot as plt

# -----------------------------
# Project Path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------
# Load Prediction File
# -----------------------------
file_path = os.path.join(BASE_DIR, "output", "district_predictions.csv")
df = pd.read_csv(file_path)

# -----------------------------
# Count Risk Levels
# -----------------------------
risk_counts = df["Predicted Risk"].value_counts()

print(risk_counts)

# -----------------------------
# Create Bar Chart
# -----------------------------
plt.figure(figsize=(8, 5))

plt.bar(
    risk_counts.index,
    risk_counts.values
)

plt.title("District-wise Malnutrition Risk Distribution")
plt.xlabel("Risk Level")
plt.ylabel("Number of Districts")

# -----------------------------
# Save Chart
# -----------------------------
save_path = os.path.join(
    BASE_DIR,
    "visualizations",
    "risk_distribution.png"
)

plt.savefig(save_path)

plt.show()

print("\n✅ Chart saved successfully!")
print(save_path)
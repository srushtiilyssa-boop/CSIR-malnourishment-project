import pandas as pd
import os
import joblib

from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Project Path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------
# Load Model
# -----------------------------
model_path = os.path.join(BASE_DIR, "models", "best_model.pkl")
model = joblib.load(model_path)

# -----------------------------
# Load Dataset
# -----------------------------
file_path = os.path.join(BASE_DIR, "data", "prepared_data.csv")
df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip()

# Rename long columns
df.rename(columns={
    [c for c in df.columns if "diarrhoea" in c.lower()][0]: "Diarrhoea",
    [c for c in df.columns if "adequate diet" in c.lower()][0]: "Adequate_Diet",
    [c for c in df.columns if "anaemic" in c.lower()][0]: "Anaemia"
}, inplace=True)

# -----------------------------
# Encode State
# -----------------------------
encoder = LabelEncoder()
df["State/UT"] = encoder.fit_transform(df["State/UT"])

# -----------------------------
# Features
# -----------------------------
X = df[
    [
        "State/UT",
        "Diarrhoea",
        "Adequate_Diet",
        "Anaemia"
    ]
]

# -----------------------------
# Prediction
# -----------------------------
df["Predicted Risk"] = model.predict(X)

# Confidence Score
probabilities = model.predict_proba(X)

df["Confidence (%)"] = probabilities.max(axis=1) * 100

# -----------------------------
# Save Results
# -----------------------------
output = os.path.join(BASE_DIR, "output", "district_predictions.csv")

df.to_csv(output, index=False)

print("\n✅ Prediction completed successfully!")

print("\nOutput File:")
print(output)

print("\nFirst 10 Predictions:\n")

print(
    df[
        [
            "District Names",
            "Predicted Risk",
            "Confidence (%)"
        ]
    ].head(10)
)
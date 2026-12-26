import pandas as pd
import os
import joblib

# -----------------------------
# Project Path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------
# Load Best Model
# -----------------------------
model_path = os.path.join(BASE_DIR, "models", "best_model.pkl")
model = joblib.load(model_path)

# -----------------------------
# Feature Names
# -----------------------------
features = [
    "State/UT",
    "Diarrhoea",
    "Adequate_Diet",
    "Anaemia"
]

# -----------------------------
# Get Feature Importance
# -----------------------------
importance = model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort from highest to lowest
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========\n")
print(importance_df)

# -----------------------------
# Save CSV
# -----------------------------
output_path = os.path.join(
    BASE_DIR,
    "models",
    "feature_importance.csv"
)

importance_df.to_csv(output_path, index=False)

print("\n✅ Feature importance saved successfully!")
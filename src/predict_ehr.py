import os
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ----------------------------------------
# Paths
# ----------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_model.pkl"
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "output",
    "mapped_dataset.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "output",
    "ehr_predictions.csv"
)

# ----------------------------------------
# Load Model
# ----------------------------------------

model = joblib.load(MODEL_PATH)

# ----------------------------------------
# Load Dataset
# ----------------------------------------

df = pd.read_csv(DATASET_PATH)

# ----------------------------------------
# Encode State
# ----------------------------------------

encoder = LabelEncoder()

df["State/UT"] = encoder.fit_transform(
    df["State/UT"].astype(str)
)

# ----------------------------------------
# Features
# ----------------------------------------

X = df[
    [
        "State/UT",
        "Diarrhoea",
        "Adequate_Diet",
        "Anaemia"
    ]
]

# ----------------------------------------
# Prediction
# ----------------------------------------

prediction = model.predict(X)

confidence = model.predict_proba(X).max(axis=1)

# ----------------------------------------
# Save Results
# ----------------------------------------

df["Predicted Risk"] = prediction

df["Confidence"] = (confidence * 100).round(2)

df.to_csv(OUTPUT_PATH, index=False)

print("\nPrediction Completed Successfully!\n")

print(df.head())
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# LOAD DATASET
# ============================================================

file_path = os.path.join(
    BASE_DIR,
    "data",
    "prepared_data.csv"
)

df = pd.read_csv(
    file_path
)

print("✅ Dataset loaded successfully!")

print(
    f"Rows: {df.shape[0]}"
)

print(
    f"Columns: {df.shape[1]}"
)


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

df.columns = (
    df.columns
    .str.strip()
)


# ============================================================
# RENAME LONG COLUMNS
# ============================================================

diarrhoea_column = [
    c for c in df.columns
    if "diarrhoea" in c.lower()
][0]

diet_column = [
    c for c in df.columns
    if "adequate diet" in c.lower()
][0]

anaemia_column = [
    c for c in df.columns
    if "anaemic" in c.lower()
][0]


df.rename(
    columns={
        diarrhoea_column: "Diarrhoea",
        diet_column: "Adequate_Diet",
        anaemia_column: "Anaemia"
    },
    inplace=True
)


# ============================================================
# CLEAN REQUIRED DATA
# ============================================================

df["State/UT"] = (
    df["State/UT"]
    .astype(str)
    .str.strip()
)

df["Diarrhoea"] = pd.to_numeric(
    df["Diarrhoea"],
    errors="coerce"
)

df["Adequate_Diet"] = pd.to_numeric(
    df["Adequate_Diet"],
    errors="coerce"
)

df["Anaemia"] = pd.to_numeric(
    df["Anaemia"],
    errors="coerce"
)


# ============================================================
# REMOVE MISSING VALUES
# ============================================================

df = df.dropna(
    subset=[
        "State/UT",
        "Diarrhoea",
        "Adequate_Diet",
        "Anaemia",
        "Risk"
    ]
)

df = df.reset_index(
    drop=True
)


print(
    f"✅ Valid rows after cleaning: {len(df)}"
)


# ============================================================
# ENCODE STATE
# ============================================================

encoder = LabelEncoder()

df["State/UT"] = encoder.fit_transform(
    df["State/UT"]
)


print(
    "✅ State/UT encoding completed!"
)


# ============================================================
# FEATURES
# ============================================================

X = df[
    [
        "State/UT",
        "Diarrhoea",
        "Adequate_Diet",
        "Anaemia"
    ]
]


# ============================================================
# TARGET
# ============================================================

y = df["Risk"]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
# TRAIN MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(
    X_train,
    y_train
)


print(
    "✅ Model training completed!"
)


# ============================================================
# EVALUATION
# ============================================================

pred = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    pred
)

print(
    f"\nModel Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# SAVE MODEL
# ============================================================

model_path = os.path.join(
    BASE_DIR,
    "models",
    "malnutrition_model.pkl"
)

joblib.dump(
    model,
    model_path
)


# ============================================================
# SAVE ENCODER
# ============================================================

encoder_path = os.path.join(
    BASE_DIR,
    "models",
    "state_encoder.pkl"
)

joblib.dump(
    encoder,
    encoder_path
)


print(
    "\n✅ Model Saved Successfully!"
)

print(
    "✅ State Encoder Saved Successfully!"
)

print(
    f"\nModel: {model_path}"
)

print(
    f"Encoder: {encoder_path}"
)
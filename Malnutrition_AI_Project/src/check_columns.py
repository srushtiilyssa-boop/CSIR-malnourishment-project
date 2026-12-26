import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib


# -----------------------------
# Load dataset
# -----------------------------

DATA_PATH = "../data/prepared_data.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded")
print("Shape:", df.shape)


# -----------------------------
# Display columns
# -----------------------------

print("\nAvailable columns:")
for col in df.columns:
    print(col)


# -----------------------------
# Remove empty columns
# -----------------------------

df = df.dropna(axis=1, how="all")


# -----------------------------
# Create target column
# -----------------------------

# Change this if your dataset already has a target column

possible_targets = [
    "Malnutrition",
    "malnutrition",
    "Risk",
    "risk",
    "Classification",
    "Status"
]


target = None

for col in possible_targets:
    if col in df.columns:
        target = col
        break


# If target does not exist, create risk labels
if target is None:

    print("\nNo target column found.")

    # Use wasting/stunting/underweight related column if available

    mal_cols = [
        c for c in df.columns
        if any(word in c.lower()
               for word in ["stunt", "wast", "underweight", "malnutrition"])
    ]

    if len(mal_cols) > 0:

        target = mal_cols[0]

        print("Using target:", target)

    else:

        raise Exception(
            "No malnutrition target column found. Please check dataset."
        )


# -----------------------------
# Separate X and y
# -----------------------------

X = df.drop(columns=[target])

y = df[target]


# -----------------------------
# Convert categorical columns
# -----------------------------

for col in X.columns:

    if X[col].dtype == "object":

        encoder = LabelEncoder()

        X[col] = encoder.fit_transform(
            X[col].astype(str)
        )


# Target encoding

if y.dtype == "object":

    target_encoder = LabelEncoder()

    y = target_encoder.fit_transform(
        y.astype(str)
    )


# -----------------------------
# Handle missing values
# -----------------------------

imputer = SimpleImputer(
    strategy="median"
)

X = imputer.fit_transform(X)


# -----------------------------
# Train-test split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# Train Model
# -----------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)


model.fit(
    X_train,
    y_train
)


# -----------------------------
# Evaluation
# -----------------------------

prediction = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    prediction
)


print("\nModel Accuracy:")
print(accuracy)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediction
    )
)


print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        prediction
    )
)


# -----------------------------
# Save Model
# -----------------------------

joblib.dump(
    model,
    "../models/malnutrition_model.pkl"
)


joblib.dump(
    imputer,
    "../models/imputer.pkl"
)


print("\nModel saved successfully!")
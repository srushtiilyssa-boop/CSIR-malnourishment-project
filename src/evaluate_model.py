import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

file_path = os.path.join(BASE_DIR, "data", "prepared_data.csv")

df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip()

# Rename long columns
df.rename(columns={
    [c for c in df.columns if "diarrhoea" in c][0]: "Diarrhoea",
    [c for c in df.columns if "adequate diet" in c][0]: "Adequate_Diet",
    [c for c in df.columns if "anaemic" in c][0]: "Anaemia"
}, inplace=True)

encoder = LabelEncoder()
df["State/UT"] = encoder.fit_transform(df["State/UT"])

X = df[[
    "State/UT",
    "Diarrhoea",
    "Adequate_Diet",
    "Anaemia"
]]

y = df["Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = joblib.load(os.path.join(BASE_DIR, "models", "malnutrition_model.pkl"))

pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, pred))

print("\nClassification Report\n")
print(classification_report(y_test, pred))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, pred))
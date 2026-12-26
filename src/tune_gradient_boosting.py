import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# Project Path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------
# Load Dataset
# -----------------------------
file_path = os.path.join(BASE_DIR, "data", "prepared_data.csv")
df = pd.read_csv(file_path)

# Remove spaces from column names
df.columns = df.columns.str.strip()

# Rename long columns
df.rename(columns={
    [c for c in df.columns if "diarrhoea" in c.lower()][0]: "Diarrhoea",
    [c for c in df.columns if "adequate diet" in c.lower()][0]: "Adequate_Diet",
    [c for c in df.columns if "anaemic" in c.lower()][0]: "Anaemia"
}, inplace=True)

# Encode State
encoder = LabelEncoder()
df["State/UT"] = encoder.fit_transform(df["State/UT"])

# Features
X = df[[
    "State/UT",
    "Diarrhoea",
    "Adequate_Diet",
    "Anaemia"
]]

# Target
y = df["Risk"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Gradient Boosting Model
# -----------------------------
gb = GradientBoostingClassifier(random_state=42)

# Hyperparameter Grid
param_grid = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [2, 3]
}

# Grid Search
grid = GridSearchCV(
    estimator=gb,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(X_train, y_train)

# Best Model
best_model = grid.best_estimator_

# Prediction
pred = best_model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, pred)

print("\n========== BEST PARAMETERS ==========")
print(grid.best_params_)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report")
print(classification_report(y_test, pred))

# Save Best Model
model_path = os.path.join(BASE_DIR, "models", "best_model.pkl")
joblib.dump(best_model, model_path)

print("\n✅ Best model saved successfully!")
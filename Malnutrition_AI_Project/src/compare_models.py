import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -----------------------------
# Project Path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------
# Load Dataset
# -----------------------------
file_path = os.path.join(BASE_DIR, "data", "prepared_data.csv")
df = pd.read_csv(file_path)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Rename long column names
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

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(random_state=42),

    "Logistic Regression": LogisticRegression(max_iter=1000)
}

print("\n================ MODEL COMPARISON ================\n")

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, pred, average="weighted", zero_division=0)

    results.append([name, accuracy, precision, recall, f1])

# Display Results
results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
)

results_df = results_df.sort_values(by="Accuracy", ascending=False)

print(results_df.to_string(index=False))
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

file_path = os.path.join(BASE_DIR, "data", "cleaned_nfhs.csv")

df = pd.read_csv(file_path)

# Remove spaces from column names
df.columns = df.columns.str.strip()

# Replace '*' with missing values
df.replace("*", pd.NA, inplace=True)

# Convert numeric columns
for col in df.columns:
    if col not in ["District Names", "State/UT"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill missing numeric values with the column mean
numeric_cols = df.select_dtypes(include="number").columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

# Create Malnutrition Score
df["Malnutrition Score"] = (
    df["Children under 5 years who are stunted (height-for-age)18 (%)"] +
    df["Children under 5 years who are wasted (weight-for-height)18 (%)"] +
    df["Children under 5 years who are underweight (weight-for-age)18 (%)"]
) / 3

# Create Risk
def risk(score):
    if score < 20:
        return "Low"
    elif score < 35:
        return "Medium"
    else:
        return "High"

df["Risk"] = df["Malnutrition Score"].apply(risk)

output = os.path.join(BASE_DIR, "data", "prepared_data.csv")

df.to_csv(output, index=False)

print("✅ Dataset Prepared Successfully!")

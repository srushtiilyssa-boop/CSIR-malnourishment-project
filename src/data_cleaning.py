import pandas as pd
import os

# Get project folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load dataset
file_path = os.path.join(BASE_DIR, "data", "nfhs.csv")
df = pd.read_csv(file_path)

print("="*60)
print("DATASET SHAPE")
print("="*60)
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing numeric values with the column mean
numeric_columns = df.select_dtypes(include=['number']).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())

# Fill missing text values with 'Unknown'
text_columns = df.select_dtypes(include=['object']).columns

for col in text_columns:
    df[col] = df[col].fillna("Unknown")

print("\nAfter Cleaning")
print(df.isnull().sum())

# Save cleaned data
output_path = os.path.join(BASE_DIR, "data", "cleaned_nfhs.csv")
df.to_csv(output_path, index=False)

print("\n✅ Cleaned dataset saved as cleaned_nfhs.csv")
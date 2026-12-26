import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

file_path = os.path.join(BASE_DIR, "data", "cleaned_nfhs.csv")

df = pd.read_csv(file_path)

print("="*60)
print("ALL COLUMN NAMES")
print("="*60)

for i, col in enumerate(df.columns):
    print(f"{i+1}. {col}")
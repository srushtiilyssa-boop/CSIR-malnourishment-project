import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_file = os.path.join(BASE_DIR, "data", "prepared_data.csv")
output_file = os.path.join(BASE_DIR, "output", "mapped_dataset.csv")

df = pd.read_csv(input_file)

mapped_df = pd.DataFrame()

mapped_df["District Names"] = df["District Names"]
mapped_df["State/UT"] = df["State/UT"]

mapped_df["Diarrhoea"] = df[
    "Prevalence of diarrhoea in the 2 weeks preceding the survey (Children under age 5 years) (%)"
]

mapped_df["Adequate_Diet"] = df[
    "Total children age 6-23 months receiving an adequate diet16, 17  (%)"
]

mapped_df["Anaemia"] = df[
    "Children age 6-59 months who are anaemic (<11.0 g/dl)22 (%)"
]

mapped_df.to_csv(output_file, index=False)

print("✅ mapped_dataset.csv created successfully!") 
print(mapped_df.head())
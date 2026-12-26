import pandas as pd
import numpy as np

# -------------------------------------
# Clean Column Names
# -------------------------------------
def clean_column_names(df):
    df.columns = (
        df.columns
        .str.strip()
        .str.replace("\n", " ", regex=False)
        .str.replace("  ", " ", regex=False)
    )
    return df

# -------------------------------------
# Convert text values to numeric
# Example:
# 52% -> 52
# 1800gm -> 1800
# 37 Weeks -> 37
# -------------------------------------
def convert_numeric(df):

    for column in df.columns:

        if df[column].dtype == object:

            df[column] = (
                df[column]
                .astype(str)
                .str.replace("%", "", regex=False)
                .str.replace("gm", "", regex=False)
                .str.replace("cm", "", regex=False)
                .str.replace("Weeks", "", regex=False)
                .str.replace("Week", "", regex=False)
                .str.strip()
            )

            df[column] = pd.to_numeric(
                df[column],
                errors="ignore"
            )

    return df

# -------------------------------------
# Remove Empty Rows
# -------------------------------------
def remove_empty_rows(df):
    return df.dropna(how="all")

# -------------------------------------
# Remove Duplicate Rows
# -------------------------------------
def remove_duplicates(df):
    return df.drop_duplicates()

# -------------------------------------
# Fill Missing Values
# Numeric -> Mean
# Text -> Mode
# -------------------------------------
def fill_missing_values(df):

    for column in df.columns:

        if pd.api.types.is_numeric_dtype(df[column]):

            df[column] = df[column].fillna(df[column].mean())

        else:

            if not df[column].mode().empty:
                df[column] = df[column].fillna(df[column].mode()[0])

    return df

# -------------------------------------
# Complete Preprocessing Pipeline
# -------------------------------------
def preprocess_dataset(df):

    df = clean_column_names(df)

    df = remove_empty_rows(df)

    df = remove_duplicates(df)

    df = convert_numeric(df)

    df = fill_missing_values(df)

    return df
if __name__ == "__main__":

    df = pd.read_csv("data/prepared_data.csv")

    print("Original Shape:", df.shape)

    cleaned_df = preprocess_dataset(df)

    print("Cleaned Shape:", cleaned_df.shape)

    print("\nFirst 5 Rows:")

    print(cleaned_df.head())
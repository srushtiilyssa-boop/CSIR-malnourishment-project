st.write("✅ NEW VERSION OF column_mapper.py IS RUNNING")

import streamlit as st
import pandas as pd
import os


st.set_page_config(page_title="Smart Column Mapper", layout="wide")

st.title("🧠 Smart Column Mapper")

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Loaded Successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    columns = list(df.columns)

    st.divider()

    st.header("Map Required Columns")

    district = st.selectbox(
        "District Column",
        columns
    )

    state = st.selectbox(
        "State Column",
        columns
    )

    diarrhoea = st.selectbox(
        "Diarrhoea Column",
        columns
    )

    diet = st.selectbox(
        "Adequate Diet Column",
        columns
    )

    anaemia = st.selectbox(
        "Anaemia Column",
        columns
    )

    st.write("👇 Click the button below")

if st.button("Continue"):

    mapped_df = pd.DataFrame()

    mapped_df = pd.DataFrame()

    mapped_df["District Names"] = df[district]
    mapped_df["State/UT"] = df[state]
    mapped_df["Diarrhoea"] = df[diarrhoea]
    mapped_df["Adequate_Diet"] = df[diet]
    mapped_df["Anaemia"] = df[anaemia]

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(BASE_DIR, "output")

    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(output_dir, "mapped_dataset.csv")

    mapped_df.to_csv(save_path, index=False)

    st.success("✅ Mapping Completed Successfully!")

    st.write("Mapped Dataset")

    st.dataframe(mapped_df.head())

    st.success(f"Saved to:\n{save_path}")



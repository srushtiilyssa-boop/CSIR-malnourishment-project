import streamlit as st
import pandas as pd

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Smart Dataset Upload",
    page_icon="📂",
    layout="wide"
)

st.title("📂 Smart Dataset Upload")

st.write(
    "Upload any CSV dataset to inspect its structure before prediction."
)

# -----------------------------
# Upload CSV
# -----------------------------
uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

# -----------------------------
# Read Dataset
# -----------------------------
if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("✅ Dataset uploaded successfully!")

    # Dataset Information
    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])

    # Column Names
    st.subheader("Column Names")

    st.write(df.columns.tolist())

    # Preview
    st.subheader("First 5 Rows")

    st.dataframe(df.head())
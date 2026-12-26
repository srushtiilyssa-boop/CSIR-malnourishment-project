import streamlit as st
import pandas as pd
import os

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Geo-Specific Malnutrition Prediction",
    page_icon="🗺️",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------
# Load Prediction Data
# -----------------------------
prediction_file = os.path.join(
    BASE_DIR,
    "output",
    "district_predictions.csv"
)

df = pd.read_csv(prediction_file)

# -----------------------------
# Title
# -----------------------------
st.title("🗺️ Geo-Specific Malnutrition Prediction System")

st.markdown(
    "District Risk Analysis using NFHS Dataset"
)

st.divider()

# -----------------------------
# Statistics
# -----------------------------
total = len(df)
high = (df["Predicted Risk"] == "High").sum()
medium = (df["Predicted Risk"] == "Medium").sum()
low = (df["Predicted Risk"] == "Low").sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Districts", total)
c2.metric("🔴 High Risk", high)
c3.metric("🟡 Medium Risk", medium)
c4.metric("🟢 Low Risk", low)

st.divider()

# -----------------------------
# Map
# -----------------------------
st.header("Interactive District Map")

map_path = os.path.join(
    BASE_DIR,
    "visualizations",
    "malnutrition_map.html"
)

with open(map_path, "r", encoding="utf-8") as f:
    html = f.read()

st.components.v1.html(html, height=700)

st.divider()

# -----------------------------
# Prediction Table
# -----------------------------
st.header("District Predictions")

st.dataframe(df)

st.divider()

# -----------------------------
# Risk Distribution
# -----------------------------
st.header("Risk Distribution")

st.bar_chart(df["Predicted Risk"].value_counts())
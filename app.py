import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Geo-Specific Malnutrition AI System",
    page_icon="🧑‍⚕️",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "malnutrition_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "state_encoder.pkl")
IMAGE_MODEL_PATH = os.path.join(BASE_DIR, "models", "image_model.keras")

MAP_PATH = os.path.join(
    BASE_DIR, "visualizations", "malnutrition_map.html"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

PREDICTION_PATH = os.path.join(
    OUTPUT_DIR, "district_predictions.csv"
)
IMAGE_RESULTS_PATH = os.path.join(
    OUTPUT_DIR, "image_evaluation_results.csv"
)

FEATURE_IMPORTANCE_PATH = os.path.join(
    RESULTS_DIR, "feature_importance.csv"
)
SHAP_SUMMARY_PATH = os.path.join(
    RESULTS_DIR, "shap_summary.csv"
)
TOP_FEATURES_PATH = os.path.join(
    RESULTS_DIR, "top_features.csv"
)
SHAP_BAR_PATH = os.path.join(
    RESULTS_DIR, "shap_bar.png"
)
SHAP_SUMMARY_PLOT_PATH = os.path.join(
    RESULTS_DIR, "shap_summary.png"
)
PERFORMANCE_METRICS_PATH = os.path.join(
    RESULTS_DIR, "performance_metrics.csv"
)
PERFORMANCE_GRAPH_PATH = os.path.join(
    RESULTS_DIR, "precision_recall_f1.png"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# SESSION STATE
# ============================================================

if "ehr_result" not in st.session_state:
    st.session_state.ehr_result = None

if "image_result" not in st.session_state:
    st.session_state.image_result = None

if "image_confidence" not in st.session_state:
    st.session_state.image_confidence = None

if "image_probabilities" not in st.session_state:
    st.session_state.image_probabilities = None


# ============================================================
# TITLE
# ============================================================

st.title("🧑‍⚕️ Geo-Specific Malnutrition AI System")
st.markdown("### AI-based EHR and neonatal image analysis system")
st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a module:",
    [
        "🏠 Home",
        "📊 EHR Analysis",
        "📷 Image Analysis",
        "🔗 Combined Analysis",
        "📊 District Comparison",
        "📈 Historical Risk Tracking",
        "🗺️ District Map",
        "📈 Model Performance"
    ]
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_resource
def load_ehr_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"EHR model not found:\n{MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_state_encoder():
    if not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError(
            f"State encoder not found:\n{ENCODER_PATH}"
        )
    return joblib.load(ENCODER_PATH)


@st.cache_resource
def load_image_model():
    if not os.path.exists(IMAGE_MODEL_PATH):
        raise FileNotFoundError(
            f"Image model not found:\n{IMAGE_MODEL_PATH}"
        )

    import tensorflow as tf
    return tf.keras.models.load_model(IMAGE_MODEL_PATH)


def process_ehr_dataset(
    df,
    district,
    state,
    diarrhoea,
    diet,
    anaemia
):
    mapped_df = pd.DataFrame()

    mapped_df["District Names"] = df[district]

    mapped_df["State/UT"] = (
        df[state].astype(str).str.strip()
    )

    mapped_df["Diarrhoea"] = pd.to_numeric(
        df[diarrhoea],
        errors="coerce"
    )

    mapped_df["Adequate_Diet"] = pd.to_numeric(
        df[diet],
        errors="coerce"
    )

    mapped_df["Anaemia"] = pd.to_numeric(
        df[anaemia],
        errors="coerce"
    )

    mapped_df = mapped_df.dropna(
        subset=[
            "District Names",
            "State/UT",
            "Diarrhoea",
            "Adequate_Diet",
            "Anaemia"
        ]
    ).reset_index(drop=True)

    return mapped_df


def predict_ehr(mapped_df):
    model = load_ehr_model()
    encoder = load_state_encoder()

    state_values = (
        mapped_df["State/UT"].astype(str).str.strip()
    )

    known_states = set(encoder.classes_)
    uploaded_states = set(state_values.unique())
    unknown_states = uploaded_states - known_states

    if unknown_states:
        raise ValueError(
            "Unknown State/UT values:\n"
            + ", ".join(sorted(unknown_states))
            + "\n\nUse the same state names that were present "
              "during model training."
        )

    prediction_df = mapped_df.copy()

    prediction_df["State/UT"] = encoder.transform(
        state_values
    )

    X = prediction_df[
        [
            "State/UT",
            "Diarrhoea",
            "Adequate_Diet",
            "Anaemia"
        ]
    ].copy()

    predictions = model.predict(X)
    prediction_df["Predicted Risk"] = predictions

    return prediction_df

def explain_ehr_prediction(prediction_df, district_name, key_prefix="ehr_shap"):
    """Generate a SHAP explanation for one district prediction."""
    try:
        import shap

        model = load_ehr_model()

        feature_names = [
            "State/UT",
            "Diarrhoea",
            "Adequate_Diet",
            "Anaemia"
        ]

        row_index = prediction_df[
            prediction_df["District Names"].astype(str) == str(district_name)
        ].index

        if len(row_index) == 0:
            st.warning("Selected district was not found.")
            return

        idx = row_index[0]
        X_row = prediction_df.loc[[idx], feature_names].copy()

        # Use a small background set from the available EHR records.
        background = prediction_df[feature_names].copy()
        if len(background) > 50:
            background = background.sample(50, random_state=42)

        explainer = shap.Explainer(model, background)
        shap_output = explainer(X_row)
        values = np.asarray(shap_output.values)

        # Normalize SHAP output to one value per feature.
        if values.ndim == 3:
            predicted_class = model.predict(X_row)[0]
            class_index = list(model.classes_).index(predicted_class)
            values = values[0, :, class_index]
        elif values.ndim == 2:
            values = values[0]
        else:
            values = values.reshape(-1)

        if len(values) != len(feature_names):
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

        explanation_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": X_row.iloc[0].values,
            "SHAP Value": values.astype(float)
        })

        explanation_df["Impact"] = np.where(
            explanation_df["SHAP Value"] > 0,
            "Supports predicted class",
            np.where(
                explanation_df["SHAP Value"] < 0,
                "Opposes predicted class",
                "No significant contribution"
            )
        )

        explanation_df["Absolute Impact"] = explanation_df["SHAP Value"].abs()
        explanation_df = explanation_df.sort_values(
            "Absolute Impact", ascending=False
        ).reset_index(drop=True)

        predicted_risk = prediction_df.loc[idx, "Predicted Risk"]

        st.divider()
        st.subheader("🧠 Why did the model make this prediction?")
        st.info(
            f"District: **{district_name}** | "
            f"Predicted Risk: **{predicted_risk}**"
        )

        st.dataframe(
            explanation_df[["Feature", "Value", "SHAP Value", "Impact"]]
            .round({"SHAP Value": 4}),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Positive SHAP values support the predicted class, while "
            "negative values oppose it. Features are ranked by absolute "
            "SHAP contribution."
        )

        st.write("**Top contributing factors:**")
        for _, row in explanation_df.head(3).iterrows():
            if row["SHAP Value"] > 0:
                direction = "supports"
            elif row["SHAP Value"] < 0:
                direction = "opposes"
            else:
                direction = "has little effect on"

            st.write(
                f"• **{row['Feature']}** = {row['Value']} "
                f"({direction} the predicted class; "
                f"SHAP = {row['SHAP Value']:.4f})"
            )

    except Exception as e:
        st.warning("⚠️ SHAP explanation could not be generated.")
        st.code(str(e))


def predict_image(image_file):
    from PIL import Image

    model = load_image_model()

    image_file.seek(0)

    img = Image.open(image_file).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(
        img,
        dtype=np.float32
    ) / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )

    probabilities = np.asarray(
        prediction[0]
    ).flatten()

    predicted_index = int(
        np.argmax(probabilities)
    )

    confidence = (
        float(probabilities[predicted_index])
        * 100
    )

    class_names = [
        "Mild",
        "Moderate",
        "Normal",
        "Severe"
    ]

    if predicted_index >= len(class_names):
        predicted_class = "Unknown"
    else:
        predicted_class = class_names[predicted_index]

    probability_df = pd.DataFrame(
        {
            "Nutrition Class": class_names[:len(probabilities)],
            "Probability": probabilities[:len(class_names)] * 100
        }
    )

    return (
        predicted_class,
        confidence,
        probability_df
    )



def create_early_warning_table(prediction_df):
    """Create a model-based priority index from existing EHR predictions."""
    result = prediction_df.copy()

    risk_weights = {
        "High": 3,
        "Medium": 2,
        "Low": 1
    }

    result["Risk Weight"] = result["Predicted Risk"].map(risk_weights).fillna(0)

    try:
        model = load_ehr_model()
        feature_names = [
            "State/UT",
            "Diarrhoea",
            "Adequate_Diet",
            "Anaemia"
        ]
        X = result[feature_names].copy()
        probabilities = model.predict_proba(X)
        classes = list(model.classes_)
        predicted = result["Predicted Risk"].tolist()
        predicted_probability = []

        for i, label in enumerate(predicted):
            if label in classes:
                class_index = classes.index(label)
                predicted_probability.append(float(probabilities[i, class_index]))
            else:
                predicted_probability.append(0.0)

        result["Prediction Confidence"] = np.array(predicted_probability) * 100
    except Exception:
        result["Prediction Confidence"] = 0.0

    # Higher risk categories receive greater priority weight.
    result["Priority Index"] = (
        result["Risk Weight"] * result["Prediction Confidence"] / 3
    ).round(2)

    result["Priority"] = result["Predicted Risk"].map({
        "High": "🚨 Immediate Priority",
        "Medium": "⚠️ Watch List",
        "Low": "🟢 Monitor"
    }).fillna("Review")

    result = result.sort_values(
        ["Risk Weight", "Priority Index"],
        ascending=[False, False]
    ).reset_index(drop=True)

    return result


def display_early_warning(prediction_df, title="🚨 Early-Warning & Priority Districts", key_prefix="warning"):
    """Display prioritized districts using the existing EHR model output."""
    st.divider()
    st.subheader(title)
    st.write(
        "Automatically prioritizes districts using the existing model's "
        "predicted risk and prediction confidence. No retraining is required."
    )

    warning_df = create_early_warning_table(prediction_df)

    high_df = warning_df[warning_df["Predicted Risk"] == "High"]
    medium_df = warning_df[warning_df["Predicted Risk"] == "Medium"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🚨 Immediate Priority", len(high_df))
    with col2:
        st.metric("⚠️ Watch List", len(medium_df))
    with col3:
        st.metric("🟢 Monitor", len(warning_df[warning_df["Predicted Risk"] == "Low"]))

    st.markdown("**Top priority districts**")

    display_cols = [
        "District Names",
        "State/UT",
        "Predicted Risk",
        "Prediction Confidence",
        "Priority Index",
        "Priority"
    ]

    display_df = warning_df[display_cols].copy()
    display_df["Prediction Confidence"] = display_df["Prediction Confidence"].round(2).astype(str) + "%"

    st.dataframe(
        display_df.head(15),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Priority Index is a project-level decision-support indicator: "
        "High-risk predictions receive greater priority, with model confidence "
        "used to rank districts. It is not a clinical severity score."
    )



# ============================================================
# REGIONAL HOTSPOT DETECTION
# ============================================================

def create_regional_hotspots(prediction_df):
    """
    Identify regions with a high concentration of elevated-risk
    districts using the existing EHR predictions.

    This is a regional concentration indicator, not a clinical
    score and not a replacement for geographic GIS clustering.
    """
    df = prediction_df.copy()

    if "State/UT" not in df.columns or "Predicted Risk" not in df.columns:
        return pd.DataFrame()

    risk_weight = {
        "High": 3,
        "Medium": 2,
        "Low": 1
    }

    df["Risk Weight"] = (
        df["Predicted Risk"].map(risk_weight).fillna(0)
    )

    grouped = (
        df.groupby("State/UT", dropna=False)
        .agg(
            Districts=("District Names", "count"),
            High_Risk=("Predicted Risk", lambda x: (x == "High").sum()),
            Medium_Risk=("Predicted Risk", lambda x: (x == "Medium").sum()),
            Low_Risk=("Predicted Risk", lambda x: (x == "Low").sum()),
            Avg_Risk_Weight=("Risk Weight", "mean")
        )
        .reset_index()
    )

    grouped["Elevated_Risk_Districts"] = (
        grouped["High_Risk"] + grouped["Medium_Risk"]
    )

    grouped["High_Risk_Percent"] = (
        grouped["High_Risk"] / grouped["Districts"] * 100
    ).round(2)

    grouped["Elevated_Risk_Percent"] = (
        grouped["Elevated_Risk_Districts"]
        / grouped["Districts"]
        * 100
    ).round(2)

    # Project-level hotspot index:
    # concentration of elevated-risk districts × average risk weight.
    grouped["Hotspot Index"] = (
        grouped["Elevated_Risk_Percent"]
        * grouped["Avg_Risk_Weight"]
    ).round(2)

    def classify(row):
        if row["High_Risk"] >= 2 or row["Elevated_Risk_Percent"] >= 50:
            return "🔥 High Concentration"
        if row["Elevated_Risk_Districts"] >= 1:
            return "⚠️ Emerging Region"
        return "🟢 Lower Concentration"

    grouped["Hotspot Status"] = grouped.apply(classify, axis=1)

    return grouped.sort_values(
        ["Hotspot Index", "High_Risk", "Elevated_Risk_Districts"],
        ascending=[False, False, False]
    ).reset_index(drop=True)


def display_regional_hotspots(prediction_df):
    """Display regional concentration of elevated-risk districts."""
    hotspot_df = create_regional_hotspots(prediction_df)

    if hotspot_df.empty:
        return

    st.divider()
    st.subheader("🔥 Regional Hotspot Detection")

    st.write(
        "Identifies regions where elevated-risk districts are concentrated. "
        "This helps prioritize where closer investigation may be useful."
    )

    high_concentration = int(
        (hotspot_df["Hotspot Status"] == "🔥 High Concentration").sum()
    )

    emerging = int(
        (hotspot_df["Hotspot Status"] == "⚠️ Emerging Region").sum()
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🔥 High-Concentration Regions", high_concentration)

    with col2:
        st.metric("⚠️ Emerging Regions", emerging)

    with col3:
        st.metric("🗺️ Regions Analysed", len(hotspot_df))

    display_cols = [
        "State/UT",
        "Districts",
        "High_Risk",
        "Medium_Risk",
        "Elevated_Risk_Districts",
        "Elevated_Risk_Percent",
        "Hotspot Index",
        "Hotspot Status"
    ]

    display_df = hotspot_df[display_cols].copy()

    display_df = display_df.rename(
        columns={
            "Districts": "District Count",
            "High_Risk": "High-Risk Districts",
            "Medium_Risk": "Medium-Risk Districts",
            "Elevated_Risk_Districts": "Elevated-Risk Districts",
            "Elevated_Risk_Percent": "Elevated-Risk %",
        }
    )

    st.dataframe(
        display_df.head(15),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Hotspot Index is a project-level regional concentration indicator. "
        "It should not be interpreted as a clinical severity score or as "
        "proof that neighbouring districts form a spatial cluster."
    )


def display_ehr_summary(
    prediction_df,
    title="EHR Result"
):
    st.subheader(title)

    risk_counts = (
        prediction_df["Predicted Risk"]
        .value_counts()
    )

    high = int(
        risk_counts.get("High", 0)
    )

    medium = int(
        risk_counts.get("Medium", 0)
    )

    low = int(
        risk_counts.get("Low", 0)
    )

    total = high + medium + low

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("🔴 High Risk", high)

    with col2:
        st.metric("🟡 Medium Risk", medium)

    with col3:
        st.metric("🟢 Low Risk", low)

    with col4:
        st.metric(
            "📍 Total District Records",
            total
        )

    chart_data = pd.DataFrame(
        {
            "Risk": [
                "High",
                "Medium",
                "Low"
            ],
            "Districts": [
                high,
                medium,
                low
            ]
        }
    )

    st.subheader("📈 Risk Distribution")

    st.bar_chart(
        chart_data.set_index("Risk")
    )

    st.dataframe(
        prediction_df[
            [
                "District Names",
                "State/UT",
                "Predicted Risk"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


def display_image_summary(
    predicted_class,
    confidence,
    probability_df,
    title="Image Result"
):
    st.subheader(title)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Nutrition Class",
            predicted_class
        )

    with col2:
        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    if probability_df is not None:

        st.subheader(
            "📊 Prediction Probability"
        )

        chart_df = probability_df.set_index(
            "Nutrition Class"
        )

        st.bar_chart(
            chart_df["Probability"]
        )

        st.dataframe(
            probability_df.round(
                {"Probability": 2}
            ),
            use_container_width=True,
            hide_index=True
        )



# ============================================================
# HISTORICAL RISK TRACKING
# ============================================================

def prepare_historical_prediction_file(df):
    """Validate and standardize a district prediction dataframe."""
    required = {"District Names", "Predicted Risk"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Prediction file is missing required column(s): "
            + ", ".join(sorted(missing))
        )

    result = df.copy()

    result["District Names"] = (
        result["District Names"].astype(str).str.strip()
    )

    result["Predicted Risk"] = (
        result["Predicted Risk"].astype(str).str.strip()
    )

    result = result[
        result["District Names"].ne("")
    ].copy()

    return result


def compare_historical_risk(previous_df, current_df):
    """Compare risk levels between two real prediction datasets."""

    previous = prepare_historical_prediction_file(previous_df)
    current = prepare_historical_prediction_file(current_df)

    previous = previous.drop_duplicates(
        subset=["District Names"],
        keep="first"
    )

    current = current.drop_duplicates(
        subset=["District Names"],
        keep="first"
    )

    comparison = previous[
        ["District Names", "Predicted Risk"]
    ].rename(
        columns={"Predicted Risk": "Previous Risk"}
    ).merge(
        current[
            ["District Names", "Predicted Risk"]
        ].rename(
            columns={"Predicted Risk": "Current Risk"}
        ),
        on="District Names",
        how="inner"
    )

    risk_order = {
        "Low": 1,
        "Medium": 2,
        "High": 3
    }

    comparison["Previous Level"] = (
        comparison["Previous Risk"].map(risk_order)
    )

    comparison["Current Level"] = (
        comparison["Current Risk"].map(risk_order)
    )

    def risk_change(row):
        old_level = row["Previous Level"]
        new_level = row["Current Level"]

        if pd.isna(old_level) or pd.isna(new_level):
            return "Unclassified"

        if new_level > old_level:
            return "🔴 Risk Increased"

        if new_level < old_level:
            return "🟢 Risk Decreased"

        return "⚪ Stable"

    comparison["Risk Change"] = comparison.apply(
        risk_change,
        axis=1
    )

    comparison["Level Change"] = (
        comparison["Current Level"]
        - comparison["Previous Level"]
    )

    return comparison.sort_values(
        ["Level Change", "District Names"],
        ascending=[False, True]
    ).reset_index(drop=True)


def display_historical_risk_tracking():

    st.header("📈 Historical Risk Tracking")

    st.write(
        """
        Compare two actual district prediction datasets to identify
        changes in malnutrition risk between them.
        """
    )

    st.info(
        "📌 Upload prediction CSV files generated from different "
        "datasets or survey periods. No historical values are invented."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📂 Previous Prediction")
        previous_file = st.file_uploader(
            "Upload previous district prediction CSV",
            type=["csv"],
            key="historical_previous_upload"
        )

    with col2:
        st.subheader("📂 Current Prediction")
        current_file = st.file_uploader(
            "Upload current district prediction CSV",
            type=["csv"],
            key="historical_current_upload"
        )

    if previous_file is None or current_file is None:
        st.warning(
            "Upload both files to compare district risk."
        )
        st.caption(
            "Each file should contain at least: "
            "District Names and Predicted Risk."
        )
        return

    try:
        previous_df = pd.read_csv(previous_file)
        current_df = pd.read_csv(current_file)

        comparison = compare_historical_risk(
            previous_df,
            current_df
        )

    except Exception as e:
        st.error("❌ Historical comparison failed.")
        st.code(str(e))
        return

    if comparison.empty:
        st.warning(
            "⚠️ No matching districts were found in the two files."
        )
        return

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    increased = int(
        (comparison["Risk Change"] == "🔴 Risk Increased").sum()
    )

    decreased = int(
        (comparison["Risk Change"] == "🟢 Risk Decreased").sum()
    )

    stable = int(
        (comparison["Risk Change"] == "⚪ Stable").sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📍 Districts Compared", len(comparison))

    with col2:
        st.metric("🔴 Risk Increased", increased)

    with col3:
        st.metric("🟢 Risk Decreased", decreased)

    with col4:
        st.metric("⚪ Stable", stable)

    # --------------------------------------------------------
    # BEFORE / CURRENT DISTRIBUTION
    # --------------------------------------------------------

    st.divider()
    st.subheader("📊 Risk Distribution: Previous vs Current")

    previous_counts = (
        comparison["Previous Risk"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )

    current_counts = (
        comparison["Current Risk"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )

    distribution_df = pd.DataFrame(
        {
            "Previous": previous_counts.values,
            "Current": current_counts.values
        },
        index=["High", "Medium", "Low"]
    )

    st.bar_chart(distribution_df)

    # --------------------------------------------------------
    # CHANGED DISTRICTS
    # --------------------------------------------------------

    st.divider()
    st.subheader("🚨 Districts With Changed Risk")

    changed_df = comparison[
        comparison["Risk Change"] != "⚪ Stable"
    ][
        [
            "District Names",
            "Previous Risk",
            "Current Risk",
            "Risk Change"
        ]
    ]

    if changed_df.empty:
        st.success(
            "✅ No district changed risk level."
        )
    else:
        st.dataframe(
            changed_df,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # DISTRICT HISTORY LOOKUP
    # --------------------------------------------------------

    st.divider()
    st.subheader("🔎 District History")

    districts = sorted(
        comparison["District Names"].unique().tolist()
    )

    selected_district = st.selectbox(
        "Select a district",
        districts,
        key="historical_district_select"
    )

    selected = comparison[
        comparison["District Names"] == selected_district
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Previous Risk",
            selected["Previous Risk"]
        )

    with col2:
        st.metric(
            "Current Risk",
            selected["Current Risk"]
        )

    with col3:
        st.metric(
            "Change",
            selected["Risk Change"]
        )

    # --------------------------------------------------------
    # DOWNLOAD REPORT
    # --------------------------------------------------------

    st.divider()
    st.subheader("💾 Historical Comparison Report")

    download_df = comparison[
        [
            "District Names",
            "Previous Risk",
            "Current Risk",
            "Risk Change"
        ]
    ]

    st.download_button(
        "⬇️ Download Risk Change Report",
        data=download_df.to_csv(index=False).encode("utf-8"),
        file_name="historical_risk_comparison.csv",
        mime="text/csv",
        key="historical_download"
    )

    st.caption(
        "This is a project-level analytical comparison. "
        "It does not establish clinical or epidemiological causation."
    )


# ============================================================
# HOME
# ============================================================

if page == "🏠 Home":

    st.header("Welcome 👋")

    st.write(
        """
        The Geo-Specific Malnutrition AI System combines
        health-record analysis, neonatal image analysis,
        and district-level geographic visualization.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            "📊 **EHR Analysis**\n\n"
            "Upload health data and predict "
            "district-level malnutrition risk."
        )

    with col2:
        st.info(
            "📷 **Image Analysis**\n\n"
            "Upload a neonatal image and predict "
            "the nutrition class."
        )

    with col3:
        st.info(
            "🗺️ **District Map**\n\n"
            "Visualize district-wise malnutrition risk."
        )

    st.divider()

    st.subheader("🔍 System Workflow")

    st.markdown(
        """
        **EHR Dataset**
        ↓  
        **Column Mapping**
        ↓  
        **State Encoding**
        ↓  
        **EHR AI Prediction**
        ↓  
        **District-wise Risk**
        ↓  
        **Geospatial Map**
        """
    )

    st.markdown(
        """
        **Neonatal Image**
        ↓  
        **Image Preprocessing**
        ↓  
        **Image AI Model**
        ↓  
        **Nutrition Classification**
        """
    )


# ============================================================
# EHR ANALYSIS
# ============================================================

elif page == "📊 EHR Analysis":

    st.header("📊 EHR Dataset Analysis")

    st.write(
        "Upload a CSV dataset to analyze district-level "
        "malnutrition risk."
    )

    uploaded_file = st.file_uploader(
        "Upload EHR Dataset",
        type=["csv"],
        key="ehr_upload"
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(
                uploaded_file
            )

            st.success(
                "✅ Dataset uploaded successfully!"
            )

        except Exception as e:

            st.error(
                "❌ Could not read the CSV file."
            )

            st.code(str(e))
            st.stop()

        st.subheader(
            "📋 Dataset Information"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Rows",
                f"{df.shape[0]:,}"
            )

        with col2:
            st.metric(
                "Columns",
                df.shape[1]
            )

        with col3:
            st.metric(
                "Missing Values",
                f"{int(df.isnull().sum().sum()):,}"
            )

        st.subheader(
            "Dataset Preview"
        )

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        st.divider()

        st.subheader(
            "🧠 Map Dataset Columns"
        )

        columns = list(df.columns)

        district = st.selectbox(
            "District Column",
            columns,
            key="district_column"
        )

        state = st.selectbox(
            "State Column",
            columns,
            key="state_column"
        )

        diarrhoea = st.selectbox(
            "Diarrhoea Column",
            columns,
            key="diarrhoea_column"
        )

        diet = st.selectbox(
            "Adequate Diet Column",
            columns,
            key="diet_column"
        )

        anaemia = st.selectbox(
            "Anaemia Column",
            columns,
            key="anaemia_column"
        )

        if st.button(
            "Continue with Mapping",
            type="primary",
            key="ehr_mapping_button"
        ):

            try:

                mapped_df = process_ehr_dataset(
                    df,
                    district,
                    state,
                    diarrhoea,
                    diet,
                    anaemia
                )

                st.success(
                    "✅ Columns mapped successfully!"
                )

                st.subheader(
                    "📋 Mapped Dataset"
                )

                st.dataframe(
                    mapped_df.head(),
                    use_container_width=True
                )

                st.write(
                    f"**Valid rows:** {len(mapped_df):,}"
                )

                mapped_path = os.path.join(
                    OUTPUT_DIR,
                    "mapped_dataset.csv"
                )

                mapped_df.to_csv(
                    mapped_path,
                    index=False
                )

                prediction_df = predict_ehr(
                    mapped_df
                )

                prediction_df.to_csv(
                    PREDICTION_PATH,
                    index=False
                )

                st.success(
                    "✅ EHR prediction completed!"
                )

                display_ehr_summary(
                    prediction_df,
                    "🎯 Malnutrition Risk Prediction"
                )

                display_early_warning(
                    prediction_df,
                    "🚨 Early-Warning & Priority Districts",
                    key_prefix="ehr_warning"
                )

                display_regional_hotspots(
                    prediction_df
                )

                shap_district = st.selectbox(
                    "Select a district to explain",
                    prediction_df["District Names"].astype(str).tolist(),
                    key="ehr_shap_district"
                )

                explain_ehr_prediction(
                    prediction_df,
                    shap_district,
                    key_prefix="ehr_shap"
                )

                st.subheader(
                    "💾 Download Results"
                )

                result_df = prediction_df[
                    [
                        "District Names",
                        "State/UT",
                        "Predicted Risk"
                    ]
                ]

                st.download_button(
                    label="⬇️ Download Predictions CSV",
                    data=result_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="district_predictions.csv",
                    mime="text/csv",
                    key="ehr_download"
                )

            except Exception as e:

                st.error(
                    "❌ EHR analysis failed."
                )

                st.code(str(e))


# ============================================================
# IMAGE ANALYSIS
# ============================================================

elif page == "📷 Image Analysis":

    st.header(
        "📷 Neonatal Image Analysis"
    )

    st.write(
        "Upload a neonatal image to predict the nutrition class."
    )

    uploaded_image = st.file_uploader(
        "Upload Neonatal Image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ],
        key="image_upload"
    )

    if uploaded_image is not None:

        try:

            from PIL import Image

            uploaded_image.seek(0)

            preview = Image.open(
                uploaded_image
            ).convert("RGB")

            st.subheader(
                "🖼️ Uploaded Image"
            )

            st.image(
                preview,
                caption="Uploaded neonatal image",
                width=400
            )

            if st.button(
                "Run Image Analysis",
                type="primary",
                key="image_analysis_button"
            ):

                with st.spinner(
                    "Running image analysis..."
                ):

                    (
                        predicted_class,
                        confidence,
                        probability_df
                    ) = predict_image(
                        uploaded_image
                    )

                st.session_state.image_result = (
                    predicted_class
                )

                st.session_state.image_confidence = (
                    confidence
                )

                st.session_state.image_probabilities = (
                    probability_df
                )

                st.success(
                    "✅ Image analysis completed!"
                )

            if st.session_state.image_result is not None:

                display_image_summary(
                    st.session_state.image_result,
                    st.session_state.image_confidence,
                    st.session_state.image_probabilities,
                    "🎯 Nutrition Prediction"
                )

                st.subheader(
                    "📝 Result Interpretation"
                )

                predicted_class = (
                    st.session_state.image_result
                )

                if predicted_class == "Normal":

                    st.success(
                        "The image model classified this "
                        "sample as Normal."
                    )

                elif predicted_class == "Mild":

                    st.warning(
                        "The image model classified this "
                        "sample as Mild."
                    )

                elif predicted_class == "Moderate":

                    st.warning(
                        "The image model classified this "
                        "sample as Moderate."
                    )

                elif predicted_class == "Severe":

                    st.error(
                        "The image model classified this "
                        "sample as Severe."
                    )

                st.caption(
                    "This AI prediction is intended for "
                    "research/project demonstration and "
                    "should not replace clinical assessment."
                )

        except Exception as e:

            st.error(
                "❌ Image prediction failed."
            )

            st.code(str(e))


# ============================================================
# COMBINED ANALYSIS
# ============================================================

elif page == "🔗 Combined Analysis":

    st.header(
        "🔗 Combined EHR + Image Analysis"
    )

    st.write(
        """
        Run the EHR and neonatal image models in the same
        analysis session and view their outputs together.
        """
    )

    st.info(
        "📌 The EHR model provides district-level risk, while "
        "the image model provides an individual neonatal "
        "nutrition classification."
    )

    st.divider()

    # ========================================================
    # PART 1 — EHR
    # ========================================================

    st.subheader(
        "📊 Part 1 — EHR Analysis"
    )

    combined_ehr_file = st.file_uploader(
        "Upload EHR CSV",
        type=["csv"],
        key="combined_ehr_upload"
    )

    if combined_ehr_file is not None:

        try:

            combined_df = pd.read_csv(
                combined_ehr_file
            )

            st.success(
                "✅ EHR dataset loaded!"
            )

            columns = list(
                combined_df.columns
            )

            col1, col2 = st.columns(2)

            with col1:

                combined_district = st.selectbox(
                    "District Column",
                    columns,
                    key="combined_district"
                )

                combined_state = st.selectbox(
                    "State Column",
                    columns,
                    key="combined_state"
                )

                combined_diarrhoea = st.selectbox(
                    "Diarrhoea Column",
                    columns,
                    key="combined_diarrhoea"
                )

            with col2:

                combined_diet = st.selectbox(
                    "Adequate Diet Column",
                    columns,
                    key="combined_diet"
                )

                combined_anaemia = st.selectbox(
                    "Anaemia Column",
                    columns,
                    key="combined_anaemia"
                )

            if st.button(
                "Run EHR Analysis",
                key="combined_ehr_button",
                type="primary"
            ):

                with st.spinner(
                    "Running EHR prediction..."
                ):

                    mapped_combined = process_ehr_dataset(
                        combined_df,
                        combined_district,
                        combined_state,
                        combined_diarrhoea,
                        combined_diet,
                        combined_anaemia
                    )

                    ehr_result = predict_ehr(
                        mapped_combined
                    )

                ehr_result.to_csv(
                    PREDICTION_PATH,
                    index=False
                )

                # IMPORTANT:
                # Store the result so it survives Streamlit reruns.
                st.session_state.ehr_result = (
                    ehr_result
                )

                st.success(
                    "✅ EHR analysis completed!"
                )

        except Exception as e:

            st.error(
                "❌ EHR analysis failed."
            )

            st.code(str(e))

    # Display EHR result even after the image button
    # causes Streamlit to rerun the script.
    if st.session_state.ehr_result is not None:

        display_ehr_summary(
            st.session_state.ehr_result,
            "🎯 EHR Prediction Result"
        )

        display_early_warning(
            st.session_state.ehr_result,
            "🚨 Early-Warning & Priority Districts",
            key_prefix="combined_warning"
        )
        display_regional_hotspots(
            st.session_state.ehr_result
        )

        combined_shap_df = st.session_state.ehr_result
        combined_shap_district = st.selectbox(
            "Select a district for SHAP explanation",
            combined_shap_df["District Names"].astype(str).tolist(),
            key="combined_shap_district"
        )

        explain_ehr_prediction(
            combined_shap_df,
            combined_shap_district,
            key_prefix="combined_shap"
        )

    st.divider()

    # ========================================================
    # PART 2 — IMAGE
    # ========================================================

    st.subheader(
        "📷 Part 2 — Neonatal Image Analysis"
    )

    combined_image = st.file_uploader(
        "Upload Neonatal Image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ],
        key="combined_image_upload"
    )

    if combined_image is not None:

        try:

            from PIL import Image

            combined_image.seek(0)

            preview = Image.open(
                combined_image
            ).convert("RGB")

            st.image(
                preview,
                caption="Uploaded neonatal image",
                width=350
            )

            if st.button(
                "Run Image Analysis",
                key="combined_image_button",
                type="primary"
            ):

                with st.spinner(
                    "Running image prediction..."
                ):

                    (
                        image_result,
                        image_confidence,
                        probability_df
                    ) = predict_image(
                        combined_image
                    )

                # IMPORTANT:
                # Store image result in session state too.
                # This prevents the EHR result from disappearing
                # when Streamlit reruns after this button.
                st.session_state.image_result = (
                    image_result
                )

                st.session_state.image_confidence = (
                    image_confidence
                )

                st.session_state.image_probabilities = (
                    probability_df
                )

                st.success(
                    "✅ Image analysis completed!"
                )

        except Exception as e:

            st.error(
                "❌ Image analysis failed."
            )

            st.code(str(e))

    # Display image result after reruns.
    if st.session_state.image_result is not None:

        display_image_summary(
            st.session_state.image_result,
            st.session_state.image_confidence,
            st.session_state.image_probabilities,
            "🎯 Image Prediction Result"
        )

    # ========================================================
    # COMBINED SUMMARY
    # ========================================================

    if (
        st.session_state.ehr_result is not None
        or st.session_state.image_result is not None
    ):

        st.divider()

        st.subheader(
            "📌 Combined Result Summary"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.info(
                "### 📊 EHR Result"
            )

            if st.session_state.ehr_result is not None:

                ehr_result = (
                    st.session_state.ehr_result
                )

                risk_counts = (
                    ehr_result[
                        "Predicted Risk"
                    ].value_counts()
                )

                high = int(
                    risk_counts.get(
                        "High",
                        0
                    )
                )

                medium = int(
                    risk_counts.get(
                        "Medium",
                        0
                    )
                )

                low = int(
                    risk_counts.get(
                        "Low",
                        0
                    )
                )

                st.write(
                    f"🔴 High Risk Districts: **{high}**"
                )

                st.write(
                    f"🟡 Medium Risk Districts: **{medium}**"
                )

                st.write(
                    f"🟢 Low Risk Districts: **{low}**"
                )

            else:

                st.write(
                    "EHR analysis not performed."
                )

        with col2:

            st.info(
                "### 📷 Image Result"
            )

            if st.session_state.image_result is not None:

                st.write(
                    "Nutrition Class: "
                    f"**{st.session_state.image_result}**"
                )

                st.write(
                    "Confidence: "
                    f"**{st.session_state.image_confidence:.2f}%**"
                )

            else:

                st.write(
                    "Image analysis not performed."
                )

        st.divider()

        st.subheader(
            "🧠 Combined Interpretation"
        )

        if (
            st.session_state.ehr_result is not None
            and st.session_state.image_result is not None
        ):

            st.success(
                "✅ Both EHR and image analyses are available."
            )

            st.write(
                """
                The EHR result represents population/district-level
                risk, while the image result represents the
                nutrition classification of the uploaded neonatal
                image. They are displayed together for complementary
                assessment and are not mathematically merged into a
                single risk score.
                """
            )

        elif st.session_state.ehr_result is not None:

            st.info(
                "EHR analysis is available. Upload and analyze "
                "a neonatal image to complete the two-module view."
            )

        else:

            st.info(
                "Image analysis is available. Upload and analyze "
                "an EHR dataset to complete the two-module view."
            )

        st.divider()

        if st.button(
            "🔄 Clear Combined Results",
            key="clear_combined"
        ):

            st.session_state.ehr_result = None
            st.session_state.image_result = None
            st.session_state.image_confidence = None
            st.session_state.image_probabilities = None

            st.rerun()


# ============================================================
# DISTRICT COMPARISON & DECISION SUPPORT
# ============================================================

elif page == "📊 District Comparison":

    st.header("📊 District Comparison & Decision Support")

    st.write(
        """
        Compare two districts using the EHR indicators and the
        existing model predictions. This helps identify which
        district has greater priority for further investigation.
        """
    )

    comparison_df = st.session_state.get("ehr_result")

    if comparison_df is None or comparison_df.empty:

        # Fall back to the latest saved prediction file.
        prediction_path = os.path.join(
            OUTPUT_DIR,
            "district_predictions.csv"
        )

        if os.path.exists(prediction_path):

            try:
                comparison_df = pd.read_csv(prediction_path)
            except Exception as e:
                comparison_df = None
                st.error("❌ Could not load the latest prediction file.")
                st.code(str(e))

    if comparison_df is None or comparison_df.empty:

        st.warning(
            "⚠️ No EHR prediction data is available yet. "
            "Run an EHR analysis first."
        )

    elif "District Names" not in comparison_df.columns:

        st.error(
            "❌ District Names column is missing from the prediction data."
        )

    else:

        comparison_df = comparison_df.copy()
        comparison_df["District Names"] = (
            comparison_df["District Names"].astype(str)
        )

        districts = sorted(
            comparison_df["District Names"].dropna().unique().tolist()
        )

        if len(districts) < 2:

            st.warning(
                "⚠️ At least two districts are required for comparison."
            )

        else:

            col1, col2 = st.columns(2)

            with col1:
                district_a = st.selectbox(
                    "Select District A",
                    districts,
                    index=0,
                    key="comparison_district_a"
                )

            with col2:
                default_b = 1 if len(districts) > 1 else 0
                district_b = st.selectbox(
                    "Select District B",
                    districts,
                    index=default_b,
                    key="comparison_district_b"
                )

            if district_a == district_b:

                st.info(
                    "ℹ️ Select two different districts to compare them."
                )

            else:

                row_a = comparison_df[
                    comparison_df["District Names"] == district_a
                ].iloc[0]

                row_b = comparison_df[
                    comparison_df["District Names"] == district_b
                ].iloc[0]

                # ------------------------------------------------
                # PREDICTION SUMMARY
                # ------------------------------------------------

                st.divider()
                st.subheader("🎯 Prediction Comparison")

                risk_order = {
                    "Low": 1,
                    "Medium": 2,
                    "High": 3
                }

                risk_a = str(row_a.get("Predicted Risk", "Unknown"))
                risk_b = str(row_b.get("Predicted Risk", "Unknown"))

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        f"District A — {district_a}",
                        risk_a
                    )

                with col2:
                    st.metric(
                        f"District B — {district_b}",
                        risk_b
                    )

                if (
                    risk_a in risk_order
                    and risk_b in risk_order
                ):

                    if risk_order[risk_a] > risk_order[risk_b]:
                        st.warning(
                            f"🚨 **{district_a}** has the higher predicted "
                            "risk and should receive greater attention."
                        )
                    elif risk_order[risk_b] > risk_order[risk_a]:
                        st.warning(
                            f"🚨 **{district_b}** has the higher predicted "
                            "risk and should receive greater attention."
                        )
                    else:
                        st.info(
                            f"Both districts have the same predicted "
                            f"risk level: **{risk_a}**."
                        )

                # ------------------------------------------------
                # INDICATOR COMPARISON
                # ------------------------------------------------

                available_indicators = [
                    c for c in [
                        "Diarrhoea",
                        "Adequate_Diet",
                        "Anaemia"
                    ]
                    if c in comparison_df.columns
                ]

                if available_indicators:

                    st.subheader("📋 EHR Indicator Comparison")

                    comparison_table = pd.DataFrame({
                        "Indicator": available_indicators,
                        district_a: [
                            row_a[c] for c in available_indicators
                        ],
                        district_b: [
                            row_b[c] for c in available_indicators
                        ]
                    })

                    st.dataframe(
                        comparison_table,
                        use_container_width=True,
                        hide_index=True
                    )

                # ------------------------------------------------
                # DIFFERENCE SUMMARY
                # ------------------------------------------------

                st.subheader("🔎 Key Differences")

                for indicator in available_indicators:

                    try:
                        value_a = float(row_a[indicator])
                        value_b = float(row_b[indicator])
                        difference = value_a - value_b

                        if abs(difference) < 1e-9:
                            statement = "Both districts have the same value."
                        elif difference > 0:
                            statement = (
                                f"{district_a} is higher by "
                                f"{abs(difference):.2f}."
                            )
                        else:
                            statement = (
                                f"{district_b} is higher by "
                                f"{abs(difference):.2f}."
                            )

                        st.write(
                            f"**{indicator}:** {statement}"
                        )

                    except (TypeError, ValueError):
                        pass

                # ------------------------------------------------
                # DECISION SUPPORT
                # ------------------------------------------------

                st.divider()
                st.subheader("🧭 Decision-Support Summary")

                higher_priority = None

                if risk_a in risk_order and risk_b in risk_order:
                    if risk_order[risk_a] > risk_order[risk_b]:
                        higher_priority = district_a
                    elif risk_order[risk_b] > risk_order[risk_a]:
                        higher_priority = district_b

                if higher_priority:

                    st.error(
                        f"🚨 **Priority district: {higher_priority}**"
                    )

                    st.write(
                        "The district has the higher model-predicted "
                        "risk compared with the selected district. "
                        "Use the EHR indicators and SHAP explanation "
                        "to investigate the factors contributing to "
                        "the prediction."
                    )

                else:

                    st.info(
                        "Both selected districts have the same predicted "
                        "risk level. Use the indicator comparison and "
                        "SHAP explanation for further investigation."
                    )

                st.caption(
                    "This comparison is a model-based decision-support "
                    "tool for research and project demonstration. "
                    "It does not replace professional public-health or "
                    "clinical assessment."
                )


# ============================================================
# HISTORICAL RISK TRACKING
# ============================================================

elif page == "📈 Historical Risk Tracking":

    display_historical_risk_tracking()


# ============================================================
# DISTRICT MAP
# ============================================================

elif page == "🗺️ District Map":

    st.header(
        "🗺️ District-wise Malnutrition Risk Map"
    )

    st.write(
        """
        Interactive geographic visualization of
        district-level malnutrition risk.
        """
    )

    if os.path.exists(
        PREDICTION_PATH
    ):

        try:

            latest_predictions = pd.read_csv(
                PREDICTION_PATH
            )

            st.success(
                "✅ Latest EHR prediction data found!"
            )

            st.write(
                f"**District records available:** "
                f"{len(latest_predictions):,}"
            )

            if "Predicted Risk" in (
                latest_predictions.columns
            ):

                risk_counts = (
                    latest_predictions[
                        "Predicted Risk"
                    ].value_counts()
                )

                high = int(
                    risk_counts.get(
                        "High",
                        0
                    )
                )

                medium = int(
                    risk_counts.get(
                        "Medium",
                        0
                    )
                )

                low = int(
                    risk_counts.get(
                        "Low",
                        0
                    )
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "🔴 High Risk",
                        high
                    )

                with col2:
                    st.metric(
                        "🟡 Medium Risk",
                        medium
                    )

                with col3:
                    st.metric(
                        "🟢 Low Risk",
                        low
                    )

        except Exception as e:

            st.warning(
                "⚠️ Could not read prediction data."
            )

            st.code(str(e))

    else:

        st.info(
            "No district prediction file is available yet. "
            "Run EHR analysis first."
        )

    st.divider()

    if os.path.exists(
        MAP_PATH
    ):

        st.success(
            "✅ District map loaded successfully!"
        )

        try:

            with open(
                MAP_PATH,
                "r",
                encoding="utf-8"
            ) as f:

                map_html = f.read()

            components.html(
                map_html,
                height=700,
                scrolling=True
            )

        except Exception as e:

            st.error(
                "❌ Could not display the map."
            )

            st.code(str(e))

    else:

        st.error(
            "❌ District map file not found."
        )

        st.code(MAP_PATH)


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "📈 Model Performance":

    st.header(
        "📈 Model Performance"
    )

    st.write(
        """
        Performance summary of the EHR-based malnutrition
        risk model and neonatal image classification model.
        """
    )

    # ========================================================
    # EHR MODEL
    # ========================================================

    st.divider()

    st.subheader(
        "📊 EHR Model"
    )

    ehr_accuracy = 75.35

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "EHR Model Accuracy",
            f"{ehr_accuracy:.2f}%"
        )

    with col2:

        if os.path.exists(
            MODEL_PATH
        ):

            st.success(
                "✅ EHR model available"
            )

        else:

            st.error(
                "❌ EHR model not found"
            )

    st.write(
        """
        The EHR model uses health-related information to
        predict district-level malnutrition risk as
        High, Medium, or Low.
        """
    )

    # ========================================================
    # IMAGE MODEL
    # ========================================================

    st.divider()

    st.subheader(
        "📷 Neonatal Image Model"
    )

    image_accuracy = 77.57

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Image Accuracy",
            f"{image_accuracy:.2f}%"
        )

    with col2:

        st.metric(
            "Images Evaluated",
            "214"
        )

    with col3:

        if os.path.exists(
            IMAGE_MODEL_PATH
        ):

            st.success(
                "✅ Image model available"
            )

        else:

            st.error(
                "❌ Image model not found"
            )

    # ========================================================
    # IMAGE CLASS PERFORMANCE
    # ========================================================

    st.subheader(
        "📋 Image Classification Performance"
    )

    performance_data = pd.DataFrame(
        {
            "Nutrition Class": [
                "Mild",
                "Moderate",
                "Normal",
                "Severe"
            ],
            "Precision": [
                0.82,
                0.71,
                0.79,
                0.75
            ],
            "Recall": [
                0.86,
                0.82,
                0.69,
                0.63
            ],
            "F1-Score": [
                0.84,
                0.76,
                0.74,
                0.69
            ]
        }
    )

    display_data = performance_data.copy()

    for metric in [
        "Precision",
        "Recall",
        "F1-Score"
    ]:

        display_data[metric] = (
            display_data[metric] * 100
        ).round(2).astype(str) + "%"

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    st.subheader(
        "🔲 Confusion Matrix"
    )

    confusion_data = pd.DataFrame(
        {
            "Mild": [
                70,
                3,
                9,
                3
            ],
            "Moderate": [
                4,
                41,
                2,
                11
            ],
            "Normal": [
                6,
                2,
                31,
                0
            ],
            "Severe": [
                1,
                4,
                3,
                24
            ]
        },
        index=[
            "Mild",
            "Moderate",
            "Normal",
            "Severe"
        ]
    )

    st.dataframe(
        confusion_data,
        use_container_width=True
    )

    st.caption(
        "Rows represent actual classes and columns represent "
        "predicted classes."
    )

    # ========================================================
    # SHAP ANALYSIS
    # ========================================================

    st.divider()

    st.subheader(
        "🔎 Model Explainability — SHAP"
    )

    if os.path.exists(
        TOP_FEATURES_PATH
    ):

        try:

            top_features = pd.read_csv(
                TOP_FEATURES_PATH
            )

            st.write(
                "Top features identified by SHAP analysis:"
            )

            st.dataframe(
                top_features.head(10),
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:

            st.warning(
                "Could not load SHAP feature results."
            )

            st.code(str(e))

    else:

        st.info(
            "SHAP feature results are not available."
        )

    if os.path.exists(
        SHAP_BAR_PATH
    ):

        st.image(
            SHAP_BAR_PATH,
            caption="SHAP Feature Importance"
        )

    if os.path.exists(
        SHAP_SUMMARY_PLOT_PATH
    ):

        st.image(
            SHAP_SUMMARY_PLOT_PATH,
            caption="SHAP Summary Plot"
        )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    st.subheader(
        "📌 Feature Importance"
    )

    if os.path.exists(
        FEATURE_IMPORTANCE_PATH
    ):

        try:

            feature_df = pd.read_csv(
                FEATURE_IMPORTANCE_PATH
            )

            st.dataframe(
                feature_df,
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:

            st.warning(
                "Could not load feature importance."
            )

            st.code(str(e))

    else:

        st.info(
            "Feature importance file is not available."
        )

    # ========================================================
    # PERFORMANCE FILE
    # ========================================================

    if os.path.exists(
        PERFORMANCE_METRICS_PATH
    ):

        st.subheader(
            "📊 Detailed Performance Metrics"
        )

        try:

            metrics_df = pd.read_csv(
                PERFORMANCE_METRICS_PATH
            )

            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:

            st.warning(
                "Could not load performance metrics."
            )

            st.code(str(e))

    # ========================================================
    # IMAGE EVALUATION RESULTS
    # ========================================================

    if os.path.exists(
        IMAGE_RESULTS_PATH
    ):

        st.subheader(
            "📁 Image Evaluation Results"
        )

        try:

            results_df = pd.read_csv(
                IMAGE_RESULTS_PATH
            )

            st.success(
                "✅ Detailed image evaluation results are available."
            )

            st.download_button(
                label="⬇️ Download Image Evaluation Results",
                data=results_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="image_evaluation_results.csv",
                mime="text/csv",
                key="image_results_download"
            )

        except Exception as e:

            st.warning(
                "Could not load image evaluation results."
            )

            st.code(str(e))

    # ========================================================
    # OVERALL SUMMARY
    # ========================================================

    st.divider()

    st.subheader(
        "📌 Overall System Performance"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            f"""
            **EHR Model**

            Accuracy: **{ehr_accuracy:.2f}%**

            Predicts district-level malnutrition
            risk as High, Medium, or Low.
            """
        )

    with col2:

        st.info(
            f"""
            **Image Model**

            Accuracy: **{image_accuracy:.2f}%**

            Classifies neonatal images into
            Mild, Moderate, Normal, or Severe.
            """
        )

    st.success(
        """
        ✅ EHR analysis, neonatal image analysis,
        geographic visualization, model evaluation,
        and SHAP explainability are available
        within the application.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Geo-Specific Malnutrition AI System | Research Project"
)

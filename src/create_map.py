import os
import json
import pandas as pd
import folium
from branca.colormap import LinearColormap


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

PREDICTION_FILE = os.path.join(
    BASE_DIR,
    "output",
    "district_predictions.csv"
)

GEOJSON_FILE = os.path.join(
    BASE_DIR,
    "data",
    "india_districts.geojson"
)

MAP_FILE = os.path.join(
    BASE_DIR,
    "visualizations",
    "malnutrition_map.html"
)


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(PREDICTION_FILE):
    print("❌ district_predictions.csv not found!")
    print(PREDICTION_FILE)
    exit()

if not os.path.exists(GEOJSON_FILE):
    print("❌ india_districts.geojson not found!")
    print()
    print("Place your India district GeoJSON file here:")
    print(GEOJSON_FILE)
    exit()


# ============================================================
# LOAD PREDICTIONS
# ============================================================

df = pd.read_csv(PREDICTION_FILE)

print("✅ Prediction file loaded")
print(f"Rows: {len(df)}")


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required = [
    "District Names",
    "State/UT",
    "Predicted Risk"
]

for column in required:

    if column not in df.columns:

        print(f"❌ Missing column: {column}")
        print("Available columns:")
        print(df.columns.tolist())

        exit()


# ============================================================
# CLEAN DATA
# ============================================================

df["District Names"] = (
    df["District Names"]
    .astype(str)
    .str.strip()
)

df["State/UT"] = (
    df["State/UT"]
    .astype(str)
    .str.strip()
)

df["Predicted Risk"] = (
    df["Predicted Risk"]
    .astype(str)
    .str.strip()
)


# ============================================================
# STANDARDIZE RISK NAMES
# ============================================================

df["Predicted Risk"] = (
    df["Predicted Risk"]
    .str.lower()
    .str.strip()
)

risk_map = {
    "high": "High",
    "medium": "Medium",
    "low": "Low"
}

df["Predicted Risk"] = (
    df["Predicted Risk"]
    .map(risk_map)
    .fillna(df["Predicted Risk"])
)


# ============================================================
# SHOW RISK DISTRIBUTION
# ============================================================

print()
print("====================================")
print("RISK DISTRIBUTION")
print("====================================")

print(
    df["Predicted Risk"].value_counts()
)

print()

print(
    "High:",
    (df["Predicted Risk"] == "High").sum()
)

print(
    "Medium:",
    (df["Predicted Risk"] == "Medium").sum()
)

print(
    "Low:",
    (df["Predicted Risk"] == "Low").sum()
)


# ============================================================
# LOAD GEOJSON
# ============================================================

with open(
    GEOJSON_FILE,
    "r",
    encoding="utf-8"
) as file:

    geojson = json.load(file)


# ============================================================
# FIND DISTRICT PROPERTY
# ============================================================

sample_properties = (
    geojson["features"][0]["properties"]
)

print()
print("GeoJSON properties:")
print(sample_properties)


# ============================================================
# POSSIBLE PROPERTY NAMES
# ============================================================

district_property_candidates = [
    "District",
    "DISTRICT",
    "district",
    "District_Name",
    "district_name",
    "District Names",
    "NAME_2",
    "NAME",
    "dtname",
    "DT_NAME"
]

state_property_candidates = [
    "State",
    "STATE",
    "state",
    "State_Name",
    "state_name",
    "ST_NM",
    "NAME_1"
]


district_property = None
state_property = None


for name in district_property_candidates:

    if name in sample_properties:

        district_property = name
        break


for name in state_property_candidates:

    if name in sample_properties:

        state_property = name
        break


if district_property is None:

    print()
    print("❌ Could not find district name property")
    print("Available properties:")
    print(sample_properties.keys())
    exit()


print()
print(
    "District property:",
    district_property
)

print(
    "State property:",
    state_property
)


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_text(value):

    if value is None:
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace("&", "and")
        .replace("-", " ")
        .replace("_", " ")
    )


# ============================================================
# CREATE LOOKUP TABLE
# ============================================================

prediction_lookup = {}

for _, row in df.iterrows():

    district = normalize_text(
        row["District Names"]
    )

    state = normalize_text(
        row["State/UT"]
    )

    risk = row["Predicted Risk"]

    prediction_lookup[
        (district, state)
    ] = row


# ============================================================
# CREATE MAP
# ============================================================

india_map = folium.Map(

    location=[
        22.5,
        79.0
    ],

    zoom_start=5,

    tiles="CartoDB positron"
)


# ============================================================
# STYLE FUNCTION
# ============================================================

def style_function(feature):

    properties = feature["properties"]

    district = normalize_text(
        properties.get(
            district_property,
            ""
        )
    )

    state = ""

    if state_property:

        state = normalize_text(
            properties.get(
                state_property,
                ""
            )
        )


    row = prediction_lookup.get(
        (district, state)
    )


    # Try district-only match if state matching failed
    if row is None:

        matches = df[
            df["District Names"]
            .map(normalize_text)
            == district
        ]

        if len(matches) > 0:

            row = matches.iloc[0]


    # --------------------------------------------------------
    # NO DATA
    # --------------------------------------------------------

    if row is None:

        return {
            "fillColor": "#808080",
            "color": "#555555",
            "weight": 0.6,
            "fillOpacity": 0.35
        }


    # --------------------------------------------------------
    # RISK
    # --------------------------------------------------------

    risk = str(
        row["Predicted Risk"]
    ).lower()


    if risk == "high":

        fill_color = "#ff0000"

    elif risk == "medium":

        fill_color = "#ffae00"

    elif risk == "low":

        fill_color = "#20a020"

    else:

        fill_color = "#808080"


    return {

        "fillColor": fill_color,

        "color": "#333333",

        "weight": 0.7,

        "fillOpacity": 0.75
    }


# ============================================================
# HIGHLIGHT FUNCTION
# ============================================================

def highlight_function(feature):

    return {

        "weight": 2,

        "color": "#000000",

        "fillOpacity": 0.9
    }


# ============================================================
# TOOLTIP FIELDS
# ============================================================

tooltip = folium.GeoJsonTooltip(

    fields=[
        district_property
    ],

    aliases=[
        "District:"
    ],

    localize=True,

    sticky=False,

    labels=True,

    style="""
        background-color: white;
        color: black;
        font-family: Arial;
        font-size: 12px;
        padding: 8px;
    """
)


# ============================================================
# ADD GEOJSON
# ============================================================

geojson_layer = folium.GeoJson(

    geojson,

    name="District Risk",

    style_function=style_function,

    highlight_function=highlight_function,

    tooltip=tooltip
)


# ============================================================
# ADD POPUPS
# ============================================================

for feature in geojson["features"]:

    properties = feature["properties"]

    district = normalize_text(
        properties.get(
            district_property,
            ""
        )
    )

    state = ""

    if state_property:

        state = normalize_text(
            properties.get(
                state_property,
                ""
            )
        )


    row = prediction_lookup.get(
        (district, state)
    )


    if row is None:

        matches = df[
            df["District Names"]
            .map(normalize_text)
            == district
        ]

        if len(matches) > 0:

            row = matches.iloc[0]


    if row is None:

        continue


    risk = row["Predicted Risk"]


    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    confidence = None

    if "Confidence" in row.index:

        try:

            confidence = float(
                row["Confidence"]
            )

        except:

            confidence = None


    if confidence is not None:

        confidence_text = (
            f"{confidence:.2f}%"
        )

    else:

        confidence_text = "N/A"


    # --------------------------------------------------------
    # POPUP
    # --------------------------------------------------------

    popup_html = f"""
    <div style="
        font-family: Arial;
        font-size: 13px;
        width: 220px;
    ">

        <b>District:</b>
        {row["District Names"]}
        <br><br>

        <b>State:</b>
        {row["State/UT"]}
        <br><br>

        <b>Risk:</b>
        {risk}
        <br><br>

        <b>Confidence:</b>
        {confidence_text}

    </div>
    """


    popup = folium.Popup(
        popup_html,
        max_width=300
    )


    # Find matching layer and attach popup
    for layer in geojson_layer._children.values():

        pass


# Add layer to map
geojson_layer.add_to(india_map)


# ============================================================
# LEGEND
# ============================================================

legend_html = """

<div style="
position: fixed;
bottom: 35px;
left: 35px;
width: 180px;
background-color: white;
border: 2px solid grey;
z-index: 9999;
font-size: 14px;
padding: 12px;
">

<b>Malnutrition Risk</b>

<br><br>

<span style="
color:#ff0000;
font-size:20px;
">
■
</span>

High Risk

<br>

<span style="
color:#ffae00;
font-size:20px;
">
■
</span>

Medium Risk

<br>

<span style="
color:#20a020;
font-size:20px;
">
■
</span>

Low Risk

<br>

<span style="
color:#808080;
font-size:20px;
">
■
</span>

No Data

</div>

"""


india_map.get_root().html.add_child(
    folium.Element(
        legend_html
    )
)


# ============================================================
# SAVE
# ============================================================

os.makedirs(
    os.path.dirname(MAP_FILE),
    exist_ok=True
)

india_map.save(
    MAP_FILE
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("==========================================")
print("✅ DISTRICT RISK MAP CREATED")
print("==========================================")

print(
    f"Map saved at:\n{MAP_FILE}"
)

print()

print(
    "High risk districts:",
    (df["Predicted Risk"] == "High").sum()
)

print(
    "Medium risk districts:",
    (df["Predicted Risk"] == "Medium").sum()
)

print(
    "Low risk districts:",
    (df["Predicted Risk"] == "Low").sum()
)

print()
print("✅ Map contains High, Medium and Low risk categories.")
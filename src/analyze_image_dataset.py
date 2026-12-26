import os
import pandas as pd
from collections import Counter


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# DATASET PATHS
# ============================================================

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_data",
    "Neonatal Anthropometric Image Dataset for Computer Vision–Based Growth Analysis Data"
)

LABEL_FILE = os.path.join(
    BASE_DIR,
    "data",
    "image_labels.csv"
)


# ============================================================
# PRINT PATHS
# ============================================================

print("\n==========================================")
print("IMAGE DATASET ANALYSIS")
print("==========================================")

print("\nDataset folder:")
print(DATASET_DIR)

print("\nLabel file:")
print(LABEL_FILE)


# ============================================================
# CHECK DATASET FOLDER
# ============================================================

if not os.path.exists(DATASET_DIR):

    print("\n❌ Dataset folder not found!")
    print(DATASET_DIR)
    raise SystemExit


print("\n✅ Dataset folder found!")


# ============================================================
# FIND BABY FOLDERS
# ============================================================

baby_folders = []

for item in os.listdir(DATASET_DIR):

    item_path = os.path.join(
        DATASET_DIR,
        item
    )

    if os.path.isdir(item_path):

        baby_folders.append(item)


baby_folders.sort()


print("\n==========================================")
print("BABY FOLDERS")
print("==========================================")

print(
    "Number of baby folders:",
    len(baby_folders)
)


# ============================================================
# FIND IMAGES
# ============================================================

image_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


image_records = []

skipped_folders = []


for baby in baby_folders:

    baby_path = os.path.join(
        DATASET_DIR,
        baby
    )

    images = []

    for filename in os.listdir(
        baby_path
    ):

        if filename.lower().endswith(
            image_extensions
        ):

            images.append(
                filename
            )


    if len(images) == 0:

        skipped_folders.append(
            baby
        )

        continue


    for filename in images:

        image_records.append(
            {
                "Baby": baby,
                "Image": filename
            }
        )


# ============================================================
# IMAGE SUMMARY
# ============================================================

print("\n==========================================")
print("IMAGE SUMMARY")
print("==========================================")

print(
    "Baby folders found:",
    len(baby_folders)
)

print(
    "Babies with images:",
    len(
        set(
            record["Baby"]
            for record in image_records
        )
    )
)

print(
    "Total images found:",
    len(image_records)
)

print(
    "Babies without images:",
    len(skipped_folders)
)


if skipped_folders:

    print("\nBabies without images:")

    for baby in skipped_folders:

        print(
            " -",
            baby
        )


# ============================================================
# CHECK LABEL FILE
# ============================================================

print("\n==========================================")
print("LABEL DATASET")
print("==========================================")


if not os.path.exists(LABEL_FILE):

    print("\n⚠️ Label file was not found.")

    print(
        "Expected:",
        LABEL_FILE
    )

    print(
        "\nThe image folders can still be analyzed,"
        " but class distribution cannot be calculated."
    )

    raise SystemExit


# ============================================================
# LOAD LABEL FILE
# ============================================================

try:

    labels_df = pd.read_csv(
        LABEL_FILE
    )

except Exception as e:

    print(
        "\n❌ Could not read label file."
    )

    print(
        "Error:",
        e
    )

    raise SystemExit


print(
    "\nCSV columns:"
)

print(
    list(
        labels_df.columns
    )
)

print(
    "\nNumber of rows:",
    len(labels_df)
)


# ============================================================
# FIND BABY COLUMN
# ============================================================

baby_column = None

possible_baby_columns = [
    "Baby",
    "Name",
    "Baby Name",
    "Baby_Name",
    "Folder",
    "Folder Name",
    "Folder_Name"
]


for column in possible_baby_columns:

    if column in labels_df.columns:

        baby_column = column
        break


if baby_column is None:

    print(
        "\n❌ Could not automatically find "
        "the baby-name column."
    )

    print(
        "Available columns:"
    )

    print(
        list(
            labels_df.columns
        )
    )

    print(
        "\nPlease check which column contains "
        "values such as 'Baby - 1', 'Baby - 2', etc."
    )

    raise SystemExit


print(
    "\nBaby column:",
    baby_column
)


# ============================================================
# FIND NUTRITION CLASS COLUMN
# ============================================================

class_column = None

possible_class_columns = [
    "Nutrition_Class",
    "Nutrition Class",
    "Class",
    "Label",
    "NutritionClass",
    "Nutrition"
]


for column in possible_class_columns:

    if column in labels_df.columns:

        class_column = column
        break


if class_column is None:

    print(
        "\n❌ Could not automatically find "
        "the nutrition-class column."
    )

    print(
        "Available columns:"
    )

    print(
        list(
            labels_df.columns
        )
    )

    raise SystemExit


print(
    "Nutrition class column:",
    class_column
)


# ============================================================
# CLEAN LABEL DATA
# ============================================================

labels_df[baby_column] = (
    labels_df[baby_column]
    .astype(str)
    .str.strip()
)


labels_df[class_column] = (
    labels_df[class_column]
    .astype(str)
    .str.strip()
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n==========================================")
print("NUTRITION CLASS DISTRIBUTION")
print("==========================================")


class_counts = (
    labels_df[class_column]
    .value_counts()
)


total_label_rows = len(
    labels_df
)


for nutrition_class, count in class_counts.items():

    percentage = (
        count /
        total_label_rows *
        100
    )

    print(
        f"{nutrition_class:<12}"
        f": {count:>3} babies "
        f"({percentage:.2f}%)"
    )


# ============================================================
# IMAGE COUNT PER CLASS
# ============================================================

print("\n==========================================")
print("IMAGE COUNT PER NUTRITION CLASS")
print("==========================================")


merged_records = []


for record in image_records:

    baby_name = record["Baby"]

    matching_rows = labels_df[
        labels_df[baby_column]
        == baby_name
    ]


    if len(matching_rows) == 0:

        continue


    nutrition_class = (
        matching_rows.iloc[0][
            class_column
        ]
    )


    merged_records.append(
        {
            "Baby": baby_name,
            "Image": record["Image"],
            "Nutrition_Class": nutrition_class
        }
    )


if len(merged_records) == 0:

    print(
        "\n❌ No images could be matched "
        "with the label dataset."
    )

else:

    image_df = pd.DataFrame(
        merged_records
    )


    image_class_counts = (
        image_df[
            "Nutrition_Class"
        ]
        .value_counts()
    )


    total_images = len(
        image_df
    )


    for nutrition_class, count in (
        image_class_counts.items()
    ):

        percentage = (
            count /
            total_images *
            100
        )

        print(
            f"{nutrition_class:<12}"
            f": {count:>3} images "
            f"({percentage:.2f}%)"
        )


# ============================================================
# CHECK CLASS IMBALANCE
# ============================================================

print("\n==========================================")
print("CLASS BALANCE CHECK")
print("==========================================")


if len(class_counts) > 0:

    largest_class = (
        class_counts.max()
    )

    smallest_class = (
        class_counts.min()
    )

    largest_name = (
        class_counts.idxmax()
    )

    smallest_name = (
        class_counts.idxmin()
    )


    print(
        f"Largest class : "
        f"{largest_name} ({largest_class})"
    )

    print(
        f"Smallest class: "
        f"{smallest_name} ({smallest_class})"
    )


    imbalance_ratio = (
        largest_class /
        smallest_class
    )


    print(
        f"Imbalance ratio: "
        f"{imbalance_ratio:.2f}:1"
    )


    if imbalance_ratio <= 1.5:

        print(
            "\n✅ Dataset is reasonably balanced."
        )

    elif imbalance_ratio <= 2.5:

        print(
            "\n⚠️ Mild class imbalance detected."
        )

    else:

        print(
            "\n❌ Significant class imbalance detected."
        )


# ============================================================
# CHECK ALL EXPECTED CLASSES
# ============================================================

print("\n==========================================")
print("EXPECTED NUTRITION CLASSES")
print("==========================================")


expected_classes = [
    "Mild",
    "Moderate",
    "Normal",
    "Severe"
]


for expected_class in expected_classes:

    count = int(
        class_counts.get(
            expected_class,
            0
        )
    )

    if count > 0:

        print(
            f"✅ {expected_class}: "
            f"{count}"
        )

    else:

        print(
            f"❌ {expected_class}: "
            f"NOT FOUND"
        )


# ============================================================
# CHECK FOR UNKNOWN CLASSES
# ============================================================

unknown_classes = [
    nutrition_class
    for nutrition_class in class_counts.index
    if nutrition_class not in expected_classes
]


if unknown_classes:

    print(
        "\n⚠️ Unexpected classes found:"
    )

    for nutrition_class in unknown_classes:

        print(
            " -",
            nutrition_class
        )


# ============================================================
# SAVE IMAGE INFORMATION
# ============================================================

analysis_output_dir = os.path.join(
    BASE_DIR,
    "output",
    "image_analysis"
)


os.makedirs(
    analysis_output_dir,
    exist_ok=True
)


if len(merged_records) > 0:

    output_file = os.path.join(
        analysis_output_dir,
        "image_dataset_analysis.csv"
    )

    image_df.to_csv(
        output_file,
        index=False
    )

    print(
        "\n✅ Image analysis file saved:"
    )

    print(
        output_file
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("FINAL SUMMARY")
print("==========================================")

print(
    f"Baby folders found : {len(baby_folders)}"
)

print(
    f"Images found       : {len(image_records)}"
)

print(
    f"Label rows         : {len(labels_df)}"
)

if len(merged_records) > 0:

    print(
        f"Matched images     : {len(merged_records)}"
    )


print("\nNutrition classes:")

for nutrition_class in expected_classes:

    count = int(
        class_counts.get(
            nutrition_class,
            0
        )
    )

    print(
        f"  {nutrition_class:<10}: {count}"
    )


print("\n==========================================")
print("✅ IMAGE DATASET ANALYSIS COMPLETED")
print("==========================================")
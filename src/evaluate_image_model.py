import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "image_model.keras"
)

LABELS_PATH = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_labels.csv"
)

IMAGE_DATA_FOLDER = os.path.join(
    BASE_DIR,
    "dataset_images",
    "image_data"
)


# ============================================================
# CLASS NAMES
# ============================================================

class_names = [
    "Mild",
    "Moderate",
    "Normal",
    "Severe"
]


# ============================================================
# START
# ============================================================

print("\n======================================")
print("IMAGE MODEL EVALUATION")
print("======================================")


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    print("\n❌ Image model not found:")
    print(MODEL_PATH)
    exit()


# ============================================================
# CHECK CSV
# ============================================================

if not os.path.exists(LABELS_PATH):

    print("\n❌ image_labels.csv not found:")
    print(LABELS_PATH)
    exit()


# ============================================================
# CHECK IMAGE FOLDER
# ============================================================

if not os.path.exists(IMAGE_DATA_FOLDER):

    print("\n❌ Image data folder not found:")
    print(IMAGE_DATA_FOLDER)
    exit()


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading image model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print(
    "✅ Image model loaded successfully!"
)


# ============================================================
# LOAD CSV
# ============================================================

print("\nLoading image labels...")

df = pd.read_csv(
    LABELS_PATH
)

print(
    "✅ Labels loaded successfully!"
)

print(
    f"Number of rows: {len(df)}"
)

print(
    "\nCSV columns:"
)

print(
    list(df.columns)
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

if "Name" not in df.columns:

    print(
        "\n❌ 'Name' column not found."
    )

    print(
        "Available columns:"
    )

    print(
        list(df.columns)
    )

    exit()


if "Nutrition_Class" not in df.columns:

    print(
        "\n❌ 'Nutrition_Class' column not found."
    )

    print(
        "Available columns:"
    )

    print(
        list(df.columns)
    )

    exit()


# ============================================================
# FIND DATASET MAIN FOLDER
# ============================================================

dataset_folder = None

for item in os.listdir(
    IMAGE_DATA_FOLDER
):

    full_path = os.path.join(
        IMAGE_DATA_FOLDER,
        item
    )

    if os.path.isdir(full_path):

        dataset_folder = full_path
        break


if dataset_folder is None:

    print(
        "\n❌ Could not find the main image dataset folder."
    )

    print(
        "Expected a folder inside:"
    )

    print(
        IMAGE_DATA_FOLDER
    )

    exit()


print(
    "\nImage dataset folder:"
)

print(
    dataset_folder
)


# ============================================================
# RESULTS
# ============================================================

y_true = []
y_pred = []

evaluated_images = 0
skipped_babies = 0
skipped_images = 0


# ============================================================
# PROCESS EACH BABY
# ============================================================

print("\n======================================")
print("PROCESSING IMAGES")
print("======================================")


for index, row in df.iterrows():

    baby_name = str(
        row["Name"]
    ).strip()

    actual_class = str(
        row["Nutrition_Class"]
    ).strip()


    # --------------------------------------------------------
    # Check class
    # --------------------------------------------------------

    if actual_class not in class_names:

        print(
            f"⚠️ Unknown class for {baby_name}: "
            f"{actual_class}"
        )

        skipped_babies += 1

        continue


    # --------------------------------------------------------
    # Baby folder
    # --------------------------------------------------------

    baby_folder = os.path.join(
        dataset_folder,
        baby_name
    )


    if not os.path.exists(
        baby_folder
    ):

        print(
            f"⚠️ Folder not found: {baby_name}"
        )

        skipped_babies += 1

        continue


    # --------------------------------------------------------
    # Find images
    # --------------------------------------------------------

    image_files = []

    for file in os.listdir(
        baby_folder
    ):

        extension = os.path.splitext(
            file
        )[1].lower()

        if extension in [
            ".jpg",
            ".jpeg",
            ".png"
        ]:

            image_files.append(
                file
            )


    if len(image_files) == 0:

        print(
            f"⚠️ No images found for: {baby_name}"
        )

        skipped_babies += 1

        continue


    print(
        f"\n{baby_name}"
    )

    print(
        f"Actual class: {actual_class}"
    )

    print(
        f"Images found: {len(image_files)}"
    )


    # --------------------------------------------------------
    # Process each image
    # --------------------------------------------------------

    for image_file in image_files:

        image_path = os.path.join(
            baby_folder,
            image_file
        )

        try:

            # ----------------------------------------------
            # Load image
            # ----------------------------------------------

            img = tf.keras.utils.load_img(
                image_path,
                target_size=(224, 224)
            )


            # ----------------------------------------------
            # Convert image
            # ----------------------------------------------

            img_array = tf.keras.utils.img_to_array(
                img
            )


            # ----------------------------------------------
            # Normalize
            # ----------------------------------------------

            img_array = (
                img_array / 255.0
            )


            # ----------------------------------------------
            # Add batch dimension
            # ----------------------------------------------

            img_array = np.expand_dims(
                img_array,
                axis=0
            )


            # ----------------------------------------------
            # Prediction
            # ----------------------------------------------

            prediction = model.predict(
                img_array,
                verbose=0
            )


            predicted_index = int(
                np.argmax(
                    prediction[0]
                )
            )


            predicted_class = (
                class_names[
                    predicted_index
                ]
            )


            # ----------------------------------------------
            # Save result
            # ----------------------------------------------

            y_true.append(
                actual_class
            )

            y_pred.append(
                predicted_class
            )

            evaluated_images += 1


            print(
                f"   {image_file}"
                f" → Predicted: {predicted_class}"
            )


        except Exception as e:

            skipped_images += 1

            print(
                f"   ❌ Could not process "
                f"{image_file}"
            )

            print(
                f"      {str(e)}"
            )


# ============================================================
# EVALUATION SUMMARY
# ============================================================

print("\n======================================")
print("EVALUATION COMPLETE")
print("======================================")


print(
    f"Images evaluated : {evaluated_images}"
)

print(
    f"Babies skipped   : {skipped_babies}"
)

print(
    f"Images skipped   : {skipped_images}"
)


# ============================================================
# CHECK RESULTS
# ============================================================

if len(y_true) == 0:

    print(
        "\n❌ No images were evaluated."
    )

    print(
        "Please check your dataset folder structure."
    )

    exit()


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)


print("\n======================================")
print("MODEL ACCURACY")
print("======================================")


print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n======================================")
print("CLASSIFICATION REPORT")
print("======================================")


report = classification_report(
    y_true,
    y_pred,
    labels=class_names,
    zero_division=0
)

print(
    report
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n======================================")
print("CONFUSION MATRIX")
print("======================================")


cm = confusion_matrix(
    y_true,
    y_pred,
    labels=class_names
)


cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)


print(
    cm_df
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_folder = os.path.join(
    BASE_DIR,
    "output"
)


os.makedirs(
    output_folder,
    exist_ok=True
)


results_path = os.path.join(
    output_folder,
    "image_evaluation_results.csv"
)


results_df = pd.DataFrame(
    {
        "Actual": y_true,
        "Predicted": y_pred
    }
)


results_df.to_csv(
    results_path,
    index=False
)


print("\n======================================")
print("RESULTS SAVED")
print("======================================")


print(
    results_path
)


print(
    "\n✅ Image model evaluation finished!"
)
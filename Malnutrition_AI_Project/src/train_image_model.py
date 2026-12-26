import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

# -----------------------------------------
# Project Path
# -----------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

dataset_path = os.path.join(
    BASE_DIR,
    "dataset_images",
    "classified_images"
)

# -----------------------------------------
# Image Generator
# -----------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(224,224),
    batch_size=8,
    class_mode="categorical",
    subset="training"
)

validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(224,224),
    batch_size=8,
    class_mode="categorical",
    subset="validation"
)

# -----------------------------------------
# MobileNetV2
# -----------------------------------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)

predictions = Dense(
    train_generator.num_classes,
    activation="softmax"
)(x)

model = Model(inputs=base_model.input, outputs=predictions)

# -----------------------------------------
# Compile
# -----------------------------------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------------------
# Train
# -----------------------------------------
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)

# -----------------------------------------
# Save Model# -----------------------------------------
model_path = os.path.join(
    BASE_DIR,
    "models",
    "image_model.keras"
)

model.save(model_path)

print("\n✅ Image model saved successfully!")
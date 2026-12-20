
# ============================================================
# MODULE 6 - TASK 1: IMAGE CLASSIFICATION
# Model: EfficientNetB0
# Dataset: Rock, Paper, Scissors
# ============================================================

# 1. IMPORT LIBRARIES

import random
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0


# ============================================================
# 2. CONFIGURATION
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = Path("data/image/citra_split")

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

MODEL_DIR = Path("models/image")
OUTPUT_DIR = Path("outputs/image")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "efficientnetb0_rps.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

print("=" * 60)
print("MODULE 6 - IMAGE CLASSIFICATION")
print("=" * 60)

# Pastikan dataset hasil splitting tersedia
for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    if not folder.exists():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {folder}"
        )

print("\nDataset ditemukan.")
print("Train      :", TRAIN_DIR)
print("Validation :", VAL_DIR)
print("Test       :", TEST_DIR)


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

splits = ["train", "val", "test"]
class_names = sorted(
    folder.name for folder in TRAIN_DIR.iterdir()
    if folder.is_dir()
)

print("\nDaftar kelas:", class_names)

# Menghitung jumlah gambar setiap kelas
eda_data = []

for split in splits:
    split_dir = DATA_DIR / split

    for class_name in class_names:
        class_dir = split_dir / class_name

        image_files = [
            file for file in class_dir.iterdir()
            if file.is_file()
            and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        eda_data.append({
            "Split": split,
            "Class": class_name,
            "Total Images": len(image_files)
        })

eda_df = pd.DataFrame(eda_data)

print("\nDistribusi dataset:")
print(
    eda_df.pivot(
        index="Class",
        columns="Split",
        values="Total Images"
    )
)

print("\nTotal gambar:", eda_df["Total Images"].sum())

# Visualisasi distribusi kelas
plt.figure(figsize=(10, 6))

sns.barplot(
    data=eda_df,
    x="Class",
    y="Total Images",
    hue="Split"
)

plt.title("Image Distribution per Class")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_distribution.png",
    dpi=300
)
plt.close()

# Memeriksa dimensi gambar
image_dimensions = []

for class_name in class_names:
    class_dir = TRAIN_DIR / class_name

    image_files = [
        file for file in class_dir.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    for image_path in image_files:
        with Image.open(image_path) as img:
            image_dimensions.append(img.size)

dimension_df = pd.DataFrame(
    image_dimensions,
    columns=["Width", "Height"]
)

print("\nInformasi dimensi gambar:")
print(dimension_df.describe())

print("\nFormat gambar:")
print(
    pd.Series(
        [
            file.suffix.lower()
            for class_name in class_names
            for file in (TRAIN_DIR / class_name).iterdir()
            if file.is_file()
        ]
    ).value_counts()
)

# Menampilkan contoh gambar dari setiap kelas
fig, axes = plt.subplots(
    1,
    len(class_names),
    figsize=(12, 4)
)

for index, class_name in enumerate(class_names):
    class_dir = TRAIN_DIR / class_name

    image_files = [
        file for file in class_dir.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    sample_image = random.choice(image_files)

    with Image.open(sample_image) as img:
        axes[index].imshow(img.convert("RGB"))

    axes[index].set_title(class_name)
    axes[index].axis("off")

plt.suptitle("Sample Images from Training Dataset")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sample_images.png",
    dpi=300
)
plt.close()

print("\nEDA selesai.")


# ============================================================
# 4. DATA PREPROCESSING
# ============================================================

print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

train_dataset = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_dataset = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Pastikan urutan kelas konsisten
if train_dataset.class_names != class_names:
    raise ValueError("Urutan kelas training tidak sesuai.")

if val_dataset.class_names != class_names:
    raise ValueError("Urutan kelas validation tidak sesuai.")

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

val_dataset = val_dataset.prefetch(
    buffer_size=AUTOTUNE
)

print("Ukuran gambar:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Preprocessing selesai.")


# ============================================================
# 5. DATA AUGMENTATION
# ============================================================

print("\n" + "=" * 60)
print("DATA AUGMENTATION")
print("=" * 60)

data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ],
    name="data_augmentation"
)

print("Data augmentation berhasil disiapkan.")


# ============================================================
# 6. TRANSFER LEARNING - EFFICIENTNETB0
# ============================================================

print("\n" + "=" * 60)
print("TRANSFER LEARNING: EFFICIENTNETB0")
print("=" * 60)

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Membekukan layer pretrained
base_model.trainable = False

inputs = keras.Input(
    shape=(224, 224, 3)
)

x = data_augmentation(inputs)

# EfficientNetB0 memiliki preprocessing internal
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="EfficientNetB0_RockPaperScissors"
)

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# 7. MODEL TRAINING
# ============================================================

print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Simpan model hasil training
model.save(MODEL_PATH)

# Simpan urutan nama kelas untuk test_image.py
with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=4)

# Simpan riwayat training
history_df = pd.DataFrame(history.history)

history_df.to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

print("\nTraining selesai.")
print("Model tersimpan:", MODEL_PATH)
print("Class names tersimpan:", CLASS_NAMES_PATH)


# ============================================================
# 8. VISUALISASI TRAINING
# ============================================================

print("\n" + "=" * 60)
print("TRAINING VISUALIZATION")
print("=" * 60)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# Accuracy
axes[0].plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

axes[0].plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

axes[0].set_title("Model Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True)

# Loss
axes[1].plot(
    history.history["loss"],
    label="Training Loss"
)

axes[1].plot(
    history.history["val_loss"],
    label="Validation Loss"
)

axes[1].set_title("Model Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_results.png",
    dpi=300
)

plt.close()

print("Grafik training berhasil disimpan.")
print("\nSeluruh proses training selesai.")

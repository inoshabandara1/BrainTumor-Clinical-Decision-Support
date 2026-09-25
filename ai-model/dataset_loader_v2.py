from pathlib import Path
import tensorflow as tf


# ==========================================
# DATASET PATHS
# ==========================================

DATASET_DIR = Path(
    r"C:\BrainTumorProject\dataset\Brain Tumor MRI Dataset"
)

TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = DATASET_DIR / "Testing"


# ==========================================
# SETTINGS
# ==========================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.10


# ==========================================
# TRAINING DATA
# 90% Training + 10% Validation
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=VALIDATION_SPLIT,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    shuffle=True
)


# ==========================================
# VALIDATION DATA
# ==========================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=VALIDATION_SPLIT,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    shuffle=False
)


# ==========================================
# TEST DATA
# IMPORTANT:
# Testing dataset is NOT used for training
# or validation.
# ==========================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    shuffle=False
)


# ==========================================
# DISPLAY DATASET INFORMATION
# ==========================================

print("\n===== DATASET INFORMATION =====")

print(
    "Classes:",
    train_ds.class_names
)

print(
    "Training batches:",
    tf.data.experimental.cardinality(
        train_ds
    ).numpy()
)

print(
    "Validation batches:",
    tf.data.experimental.cardinality(
        val_ds
    ).numpy()
)

print(
    "Testing batches:",
    tf.data.experimental.cardinality(
        test_ds
    ).numpy()
)


# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(
        20 / 360
    ),

    tf.keras.layers.RandomZoom(
        0.2
    ),

    tf.keras.layers.RandomFlip(
        "horizontal"
    ),

    tf.keras.layers.RandomBrightness(
        0.2
    )
])


# ==========================================
# APPLY AUGMENTATION ONLY TO TRAINING DATA
# ==========================================

def preprocess_training(
    images,
    labels
):

    images = data_augmentation(
        images,
        training=True
    )

    return images, labels


train_ds = train_ds.map(
    preprocess_training,
    num_parallel_calls=tf.data.AUTOTUNE
)


# ==========================================
# VALIDATION / TEST
# NO AUGMENTATION
# ==========================================

def preprocess_evaluation(
    images,
    labels
):

    return images, labels


val_ds = val_ds.map(
    preprocess_evaluation,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.map(
    preprocess_evaluation,
    num_parallel_calls=tf.data.AUTOTUNE
)


# ==========================================
# PREFETCH
# ==========================================

train_ds = train_ds.prefetch(
    tf.data.AUTOTUNE
)

val_ds = val_ds.prefetch(
    tf.data.AUTOTUNE
)

test_ds = test_ds.prefetch(
    tf.data.AUTOTUNE
)


# ==========================================
# FINAL MESSAGE
# ==========================================

print("\n===== FINAL DATA PIPELINE =====")

print("Training dataset ready!")
print("Validation dataset ready!")
print("Testing dataset ready!")

print("\nTrain / Validation / Test split completed successfully!")
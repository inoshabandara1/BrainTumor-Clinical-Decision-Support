from pathlib import Path
import tensorflow as tf

# Dataset path
DATASET_DIR = Path(r"C:\BrainTumorProject\dataset\Brain Tumor MRI Dataset")

TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = DATASET_DIR / "Testing"

print("Training directory:", TRAIN_DIR)
print("Testing directory:", TEST_DIR)

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Load training dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    shuffle=True,
    seed=42
)

print("Training dataset loaded successfully!")
print("Classes:", train_ds.class_names)

# Load testing dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    shuffle=False
)

print("Testing dataset loaded successfully!")
print("Testing classes:", test_ds.class_names)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(20 / 360),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomFlip("horizontal"),
])
print("Normalization and augmentation layers created successfully!")

def preprocess_training(images, labels):
    images = data_augmentation(images, training=True)
    return images, labels

def preprocess_testing(images, labels):
    return images, labels


train_ds = train_ds.map(
    preprocess_training,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.map(
    preprocess_testing,
    num_parallel_calls=tf.data.AUTOTUNE
)

# Improve input pipeline performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

print("Final preprocessing pipeline created successfully!")


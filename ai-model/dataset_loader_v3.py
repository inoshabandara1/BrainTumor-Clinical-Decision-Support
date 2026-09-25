from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split


# =========================
# DATASET CONFIGURATION
# =========================

DATASET_DIR = Path(
    r"C:\BrainTumorProject\dataset\Brain Tumor MRI Dataset"
)

TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = DATASET_DIR / "Testing"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SIZE = 0.10

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# =========================
# COLLECT TRAINING FILES
# =========================

all_files = []
all_labels = []

for class_index, class_name in enumerate(CLASS_NAMES):

    class_folder = TRAIN_DIR / class_name

    files = [
        file
        for file in class_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    ]

    for file in files:
        all_files.append(str(file))
        all_labels.append(class_index)


print("\n===== ORIGINAL TRAINING DATA =====")
print("Total images:", len(all_files))


# =========================
# STRATIFIED TRAIN/VALIDATION SPLIT
# =========================

train_files, val_files, train_labels, val_labels = train_test_split(
    all_files,
    all_labels,
    test_size=VALIDATION_SIZE,
    random_state=SEED,
    stratify=all_labels
)


# =========================
# LOAD TEST FILES
# =========================

test_files = []
test_labels = []

for class_index, class_name in enumerate(CLASS_NAMES):

    class_folder = TEST_DIR / class_name

    files = [
        file
        for file in class_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    ]

    for file in files:
        test_files.append(str(file))
        test_labels.append(class_index)


# =========================
# IMAGE LOADING FUNCTION
# =========================

def load_image(file_path, label):

    image = tf.io.read_file(file_path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image, label


# =========================
# CREATE DATASETS
# =========================

train_ds = tf.data.Dataset.from_tensor_slices(
    (train_files, train_labels)
)

val_ds = tf.data.Dataset.from_tensor_slices(
    (val_files, val_labels)
)

test_ds = tf.data.Dataset.from_tensor_slices(
    (test_files, test_labels)
)


# =========================
# SHUFFLE TRAINING DATA
# =========================

train_ds = train_ds.shuffle(
    buffer_size=len(train_files),
    seed=SEED,
    reshuffle_each_iteration=True
)


# =========================
# LOAD IMAGES
# =========================

train_ds = train_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_ds = val_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)


# =========================
# DATA AUGMENTATION
# =========================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(20 / 360),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomBrightness(0.2)
])


def augment_training(images, labels):

    images = data_augmentation(
        images,
        training=True
    )

    return images, labels


train_ds = train_ds.map(
    augment_training,
    num_parallel_calls=tf.data.AUTOTUNE
)


# =========================
# BATCH + PREFETCH
# =========================

train_ds = train_ds.batch(BATCH_SIZE)
val_ds = val_ds.batch(BATCH_SIZE)
test_ds = test_ds.batch(BATCH_SIZE)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)


# =========================
# DISPLAY SPLIT INFORMATION
# =========================

print("\n===== STRATIFIED DATA SPLIT =====")

print("Training images:", len(train_files))
print("Validation images:", len(val_files))
print("Testing images:", len(test_files))


print("\n===== CLASS DISTRIBUTION =====")

for class_index, class_name in enumerate(CLASS_NAMES):

    train_count = train_labels.count(class_index)
    val_count = val_labels.count(class_index)
    test_count = test_labels.count(class_index)

    print(
        f"{class_name}: "
        f"Train={train_count}, "
        f"Validation={val_count}, "
        f"Test={test_count}"
    )


print("\n===== DATA PIPELINE READY =====")
print("Training dataset ready!")
print("Validation dataset ready!")
print("Testing dataset ready!")
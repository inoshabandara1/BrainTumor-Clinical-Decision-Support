
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import pandas as pd
import tensorflow as tf
from tensorflow.keras import mixed_precision

from brisc_unet_model import build_unet

# ================= CONFIGURATION =================

IMAGE_SIZE = (256, 256)
BATCH_SIZE = 1
EPOCHS = 30
LEARNING_RATE = 1e-4

BASE = Path("brisc-dataset/brisc2025/segmentation_task")
SPLIT_DIR = Path("ai-model/brisc_splits_clean")
OUTPUT_DIR = Path("ai-model/brisc_unet_clean_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ================= GPU CONFIGURATION =================

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPU Devices:", gpus)

# Mixed precision helps reduce GPU memory usage.
mixed_precision.set_global_policy("mixed_float16")

# ================= LOAD SPLITS =================

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))

# ================= DATA LOADER =================

def load_image_and_mask(image_path, mask_path):

    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear"
    )

    image = tf.cast(image, tf.float32) / 255.0

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)

    mask = tf.image.resize(
        mask,
        IMAGE_SIZE,
        method="nearest"
    )

    # Provisional binary mask threshold
    mask = tf.cast(mask >= 128, tf.float32)

    return image, mask


def create_dataset(df, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            df["image"].values,
            df["mask"].values
        )
    )

    dataset = dataset.map(
        load_image_and_mask,
        num_parallel_calls=2
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=512,
            seed=42
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(1)

    return dataset


train_dataset = create_dataset(train_df, training=True)
val_dataset = create_dataset(val_df)

# ================= LOSS FUNCTION =================

def dice_loss(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    smooth = 1e-6

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=[1, 2, 3]
    )

    denominator = tf.reduce_sum(
        y_true + y_pred,
        axis=[1, 2, 3]
    )

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1.0 - tf.reduce_mean(dice)


def combined_loss(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    bce = tf.reduce_mean(
        tf.keras.losses.binary_crossentropy(
            y_true, y_pred
        )
    )

    return bce + dice_loss(y_true, y_pred)


# ================= METRICS =================

def dice_coefficient(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred >= 0.5, tf.float32)

    smooth = 1e-6

    intersection = tf.reduce_sum(y_true * y_pred)

    return (
        2.0 * intersection + smooth
    ) / (
        tf.reduce_sum(y_true) +
        tf.reduce_sum(y_pred) + smooth
    )


def iou_score(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred >= 0.5, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)

    union = tf.reduce_sum(
        y_true + y_pred - y_true * y_pred
    )

    return (intersection + 1e-6) / (union + 1e-6)


# ================= BUILD MODEL =================

model = build_unet(
    input_shape=(256, 256, 3),
    base_filters=8
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss=combined_loss,
    metrics=[dice_coefficient, iou_score]
)

model.summary()

# ================= CALLBACKS =================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            OUTPUT_DIR / "best_brisc_unet.keras"
        ),
        monitor="val_dice_coefficient",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        str(OUTPUT_DIR / "training_history.csv")
    )
]

# ================= START TRAINING =================

print("\n========== BRISC U-NET TRAINING ==========")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ================= SAVE FINAL MODEL =================

model.save(
    OUTPUT_DIR / "final_brisc_unet.keras"
)

print("\n========== TRAINING COMPLETED ==========")
print("Best model:", OUTPUT_DIR / "best_brisc_unet.keras")
print("Final model:", OUTPUT_DIR / "final_brisc_unet.keras")
print("Training history:", OUTPUT_DIR / "training_history.csv")

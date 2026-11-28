from pathlib import Path
import tensorflow as tf
import numpy as np

print("========== BRISC DATA LOADER TEST ==========")

# GPU memory configuration
gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPU:", gpus)

# Dataset paths
BASE = Path("brisc-dataset/brisc2025/segmentation_task")
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 1

image_dir = BASE / "train/images"
mask_dir = BASE / "train/masks"

# Collect matching image and mask paths
image_paths = sorted(image_dir.glob("*.jpg"))

images = []
masks = []

for image_path in image_paths:
    mask_path = mask_dir / (image_path.stem + ".png")

    if mask_path.exists():
        images.append(str(image_path))
        masks.append(str(mask_path))

print("Matched training samples:", len(images))


def load_image_and_mask(image_path, mask_path):

    # Load MRI image
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear"
    )

    image = tf.cast(image, tf.float32) / 255.0

    # Load segmentation mask
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)

    mask = tf.image.resize(
        mask,
        IMAGE_SIZE,
        method="nearest"
    )

    # Provisional binary threshold
    mask = tf.cast(mask >= 128, tf.float32)

    return image, mask


dataset = tf.data.Dataset.from_tensor_slices(
    (images, masks)
)

dataset = dataset.map(
    load_image_and_mask,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

# Test one batch
for image_batch, mask_batch in dataset.take(1):

    print("\nMRI Batch Shape:", image_batch.shape)
    print("Mask Batch Shape:", mask_batch.shape)

    print(
        "MRI Pixel Range:",
        float(tf.reduce_min(image_batch)),
        "to",
        float(tf.reduce_max(image_batch))
    )

    print(
        "Mask Values:",
        np.unique(mask_batch.numpy())
    )

    print(
        "Tumor Pixel Percentage:",
        float(tf.reduce_mean(mask_batch) * 100),
        "%"
    )

print("\n========== LOADER TEST COMPLETED ==========")

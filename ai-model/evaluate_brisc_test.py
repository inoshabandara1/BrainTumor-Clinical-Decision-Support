
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

MODEL_PATH = "ai-model/brisc_unet_clean_results/best_brisc_unet.keras"
BASE = Path("brisc-dataset/brisc2025/segmentation_task/test")

OUTPUT = Path("ai-model/brisc_unet_clean_results")
SIZE = (256, 256)
THRESHOLD = 0.3

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

model = tf.keras.models.load_model(
    MODEL_PATH, compile=False
)

results = []

image_paths = sorted((BASE / "images").glob("*.jpg"))

for index, image_path in enumerate(image_paths):

    mask_path = BASE / "masks" / (image_path.stem + ".png")

    image = np.array(
        Image.open(image_path).convert("RGB")
    )

    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    image = tf.image.resize(
        image, SIZE, method="bilinear"
    ).numpy().astype(np.float32) / 255.0

    mask = tf.image.resize(
        mask[..., None], SIZE, method="nearest"
    ).numpy()[..., 0] >= 128

    prediction = model.predict(
        image[None, ...], verbose=0
    )[0, ..., 0] >= THRESHOLD

    intersection = np.logical_and(
        mask, prediction
    ).sum()

    dice = (
        2 * intersection + 1e-7
    ) / (
        mask.sum() + prediction.sum() + 1e-7
    )

    union = np.logical_or(mask, prediction).sum()

    iou = (intersection + 1e-7) / (union + 1e-7)

    code = image_path.stem.split("_")[3]

    results.append({
        "filename": image_path.name,
        "class": code,
        "dice": dice,
        "iou": iou
    })

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(image_paths)}")

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT / "test_metrics.csv",
    index=False
)

print("\n========== FINAL TEST RESULTS ==========")
print("Test samples:", len(df))
print("\nOverall:")
print(df[["dice", "iou"]].mean().round(4))

print("\nClass-wise:")
print(df.groupby("class")[["dice", "iou"]].mean().round(4))

print("\nSaved:", OUTPUT / "test_metrics.csv")

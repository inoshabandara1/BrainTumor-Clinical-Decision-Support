
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

MODEL_PATH = "ai-model/brisc_unet_clean_results/best_brisc_unet.keras"
CSV_PATH = "ai-model/brisc_splits_clean/validation.csv"
OUTPUT_DIR = Path("ai-model/brisc_unet_clean_results")

IMAGE_SIZE = (256, 256)
THRESHOLDS = [0.3, 0.4, 0.5, 0.6]

# GPU memory configuration - BEFORE model loading
gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPU Devices:", gpus)

# Load best checkpoint
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

df = pd.read_csv(CSV_PATH)
def calculate_metrics(true_mask, prediction, threshold):

    pred_mask = prediction >= threshold

    intersection = np.logical_and(
        true_mask, pred_mask
    ).sum()

    true_pixels = true_mask.sum()
    pred_pixels = pred_mask.sum()

    dice = (
        2 * intersection + 1e-7
    ) / (
        true_pixels + pred_pixels + 1e-7
    )

    union = np.logical_or(
        true_mask, pred_mask
    ).sum()

    iou = (
        intersection + 1e-7
    ) / (
        union + 1e-7
    )

    return float(dice), float(iou)


results = []

print("Evaluating validation samples:", len(df))

for index, row in df.iterrows():

    image = np.array(
        Image.open(row["image"]).convert("RGB")
    )

    mask = np.array(
        Image.open(row["mask"]).convert("L")
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear"
    ).numpy().astype(np.float32) / 255.0

    mask = tf.image.resize(
        mask[..., None],
        IMAGE_SIZE,
        method="nearest"
    ).numpy()[..., 0] >= 128

    prediction = model.predict(
        image[None, ...],
        verbose=0
    )[0, ..., 0]

    for threshold in THRESHOLDS:

        dice, iou = calculate_metrics(
            mask, prediction, threshold
        )

        results.append({
            "class": row["class"],
            "threshold": threshold,
            "dice": dice,
            "iou": iou
        })

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(df)}")


result_df = pd.DataFrame(results)

output_csv = OUTPUT_DIR / "clean_validation_metrics.csv"
result_df.to_csv(output_csv, index=False)

print("\n========== THRESHOLD COMPARISON ==========")

print(
    result_df.groupby("threshold")[["dice", "iou"]]
    .mean()
    .round(4)
)

print("\n========== CLASS-WISE DICE ==========")

print(
    result_df.groupby(["threshold", "class"])["dice"]
    .mean()
    .unstack()
    .round(4)
)

print("\nSaved:", output_csv)
print("\nVALIDATION EVALUATION COMPLETED")

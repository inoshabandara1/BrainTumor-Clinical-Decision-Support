
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

MODEL_PATH = "ai-model/brisc_unet_clean_results/best_brisc_unet.keras"

TEST_BASE = Path(
    "brisc-dataset/brisc2025/segmentation_task/test"
)

OUTPUT_DIR = Path(
    "ai-model/brisc_unet_clean_results/test_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIZE = (256, 256)
THRESHOLD = 0.3

# GPU memory configuration
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

print("Loading clean U-Net model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

image_paths = sorted((TEST_BASE / "images").glob("*.jpg"))

results = []

for index, image_path in enumerate(image_paths):

    mask_path = TEST_BASE / "masks" / (image_path.stem + ".png")

    if not mask_path.exists():
        print("Missing mask:", mask_path)
        continue

    image = np.array(
        Image.open(image_path).convert("RGB")
    )

    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    resized_image = tf.image.resize(
        image, SIZE, method="bilinear"
    ).numpy().astype(np.float32) / 255.0

    resized_mask = tf.image.resize(
        mask[..., None], SIZE, method="nearest"
    ).numpy()[..., 0]

    true_mask = resized_mask >= 128

    prediction = model.predict(
        resized_image[None, ...], verbose=0
    )[0, ..., 0]

    predicted_mask = prediction >= THRESHOLD

    tp = int(np.logical_and(true_mask, predicted_mask).sum())
    fp = int(np.logical_and(~true_mask, predicted_mask).sum())
    fn = int(np.logical_and(true_mask, ~predicted_mask).sum())
    tn = int(np.logical_and(~true_mask, ~predicted_mask).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    fnr = fn / (fn + tp) if fn + tp else 0.0

    code = image_path.stem.split("_")[3]

    results.append({
        "filename": image_path.name,
        "class": code,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "FPR": fpr,
        "FNR": fnr
    })

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(image_paths)}")

df = pd.DataFrame(results)

# Save individual image results
individual_path = OUTPUT_DIR / "test_fp_fn_individual.csv"
df.to_csv(individual_path, index=False)

# Calculate pooled pixel-level metrics per class
summary = []

for code, group in df.groupby("class"):

    tp = group["TP"].sum()
    fp = group["FP"].sum()
    fn = group["FN"].sum()
    tn = group["TN"].sum()

    summary.append({
        "class": code,
        "samples": len(group),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "FPR": fp / (fp + tn) if fp + tn else 0,
        "FNR": fn / (fn + tp) if fn + tp else 0
    })

summary_df = pd.DataFrame(summary)

summary_path = OUTPUT_DIR / "test_fp_fn_class_summary.csv"
summary_df.to_csv(summary_path, index=False)

print("\n========== TEST FP/FN ANALYSIS ==========")
print("\nClass-wise pooled pixel metrics:")

print(
    summary_df[
        ["class", "samples", "precision", "recall", "FPR", "FNR"]
    ].round(5).to_string(index=False)
)

print("\nSaved individual results:", individual_path)
print("Saved class summary:", summary_path)

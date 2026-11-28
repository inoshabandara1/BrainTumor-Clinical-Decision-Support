from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ================= CONFIGURATION =================

MODEL = "ai-model/brisc_unet_clean_results/best_brisc_unet.keras"
CSV = "ai-model/brisc_splits_clean/validation.csv"

OUT = Path("ai-model/brisc_unet_clean_results/class_analysis")
OUT.mkdir(parents=True, exist_ok=True)

SIZE = (256, 256)
THRESHOLD = 0.3

CLASSES = ["gl", "me", "pi"]

# ================= GPU =================

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPU Devices:", tf.config.list_physical_devices("GPU"))

# ================= LOAD MODEL =================

model = tf.keras.models.load_model(MODEL, compile=False)
df = pd.read_csv(CSV)

results = []

print("\nAnalyzing validation samples:", len(df))

# ================= EVALUATION =================

for index, row in df.iterrows():

    image = np.array(
        Image.open(row["image"]).convert("RGB")
    )

    mask = np.array(
        Image.open(row["mask"]).convert("L")
    )

    image = tf.image.resize(
        image, SIZE, method="bilinear"
    ).numpy().astype(np.float32) / 255.0

    mask = tf.image.resize(
        mask[..., None], SIZE, method="nearest"
    ).numpy()[..., 0] >= 128

    probability = model.predict(
        image[None, ...], verbose=0
    )[0, ..., 0]

    prediction = probability >= THRESHOLD

    intersection = np.logical_and(mask, prediction).sum()
    union = np.logical_or(mask, prediction).sum()

    dice = (
        2 * intersection + 1e-7
    ) / (
        mask.sum() + prediction.sum() + 1e-7
    )

    iou = (
        intersection + 1e-7
    ) / (union + 1e-7)

    results.append({
        "class": row["class"],
        "filename": Path(row["image"]).name,
        "image": row["image"],
        "mask": row["mask"],
        "dice": float(dice),
        "iou": float(iou),
        "true_pixels": int(mask.sum()),
        "predicted_pixels": int(prediction.sum()),
        "missed_pixels": int(
            np.logical_and(mask, ~prediction).sum()
        ),
        "extra_pixels": int(
            np.logical_and(~mask, prediction).sum()
        )
    })

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(df)}")

# ================= SAVE ALL RESULTS =================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUT / "all_classes_failure_analysis.csv",
    index=False
)

# ================= CLASS SUMMARY =================

print("\n========== CLASS-WISE SUMMARY ==========")

summary = results_df.groupby("class")["dice"].agg(
    ["count", "mean", "median", "std", "min", "max"]
).round(4)

print(summary)

summary.to_csv(OUT / "class_wise_summary.csv")

# ================= BEST / MEDIAN / WORST =================

selected = []

for code in CLASSES:

    class_df = results_df[
        results_df["class"] == code
    ].sort_values("dice").reset_index(drop=True)

    if class_df.empty:
        print(f"WARNING: No samples for class {code}")
        continue

    median_dice = class_df["dice"].median()

    median_index = (
        class_df["dice"] - median_dice
    ).abs().idxmin()

    selected.extend([
        ("Best", class_df.iloc[-1]),
        ("Median", class_df.loc[median_index]),
        ("Worst", class_df.iloc[0])
    ])

    print(f"\n{code.upper()}")
    print("Best Dice:", round(class_df.iloc[-1]["dice"], 4))
    print("Median Dice:", round(median_dice, 4))
    print("Worst Dice:", round(class_df.iloc[0]["dice"], 4))

# ================= VISUALIZATION =================

fig, axes = plt.subplots(
    len(selected), 4,
    figsize=(16, 4 * len(selected))
)

for row_index, (category, item) in enumerate(selected):

    image = np.array(
        Image.open(item["image"]).convert("RGB")
    )

    mask = np.array(
        Image.open(item["mask"]).convert("L")
    )

    image = tf.image.resize(
        image, SIZE, method="bilinear"
    ).numpy() / 255.0

    mask = tf.image.resize(
        mask[..., None], SIZE, method="nearest"
    ).numpy()[..., 0] >= 128

    probability = model.predict(
        image[None, ...], verbose=0
    )[0, ..., 0]

    prediction = probability >= THRESHOLD

    overlay = image.copy()

    # Green = Ground Truth only
    # Red = Prediction only
    # Yellow = Overlap

    gt_only = mask & ~prediction
    pred_only = prediction & ~mask
    overlap = mask & prediction

    overlay[gt_only] = [0, 1, 0]
    overlay[pred_only] = [1, 0, 0]
    overlay[overlap] = [1, 1, 0]

    code = item["class"].upper()

    axes[row_index, 0].imshow(image)
    axes[row_index, 0].set_title(
        f"{code} - {category} - MRI"
    )

    axes[row_index, 1].imshow(mask, cmap="gray")
    axes[row_index, 1].set_title("Ground Truth")

    axes[row_index, 2].imshow(prediction, cmap="gray")
    axes[row_index, 2].set_title("U-Net Prediction")

    axes[row_index, 3].imshow(overlay)
    axes[row_index, 3].set_title(
        f"Overlay - Dice {item['dice']:.4f}"
    )

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = OUT / "best_median_worst_visualization.png"

plt.savefig(figure_path, dpi=140, bbox_inches="tight")
plt.close()

print("\nSaved all results:", OUT / "all_classes_failure_analysis.csv")
print("Saved class summary:", OUT / "class_wise_summary.csv")
print("Saved visualization:", figure_path)

print("\nCLEAN ALL-CLASS ANALYSIS COMPLETED")

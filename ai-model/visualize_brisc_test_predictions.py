
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

MODEL_PATH = "ai-model/brisc_unet_clean_results/best_brisc_unet.keras"
CSV_PATH = "ai-model/brisc_unet_clean_results/test_metrics.csv"

TEST_BASE = Path("brisc-dataset/brisc2025/segmentation_task/test")
IMAGE_DIR = TEST_BASE / "images"
MASK_DIR = TEST_BASE / "masks"

OUTPUT_DIR = Path("ai-model/brisc_unet_clean_results/test_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_IMAGE = OUTPUT_DIR / "test_best_median_worst.png"

SIZE = (256, 256)
THRESHOLD = 0.3

# GPU memory configuration
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

print("Loading clean U-Net model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

df = pd.read_csv(CSV_PATH)

classes = ["gl", "me", "pi"]
categories = ["Best", "Median", "Worst"]

fig, axes = plt.subplots(
    9, 4,
    figsize=(16, 27)
)

for class_index, code in enumerate(classes):

    class_df = df[df["class"] == code].copy()

    # Select best, median and worst test samples by Dice
    selected = [
        class_df.loc[class_df["dice"].idxmax()],
        class_df.iloc[
            (class_df["dice"] - class_df["dice"].median())
            .abs().argsort().iloc[0]
        ],
        class_df.loc[class_df["dice"].idxmin()]
    ]

    for category_index, sample in enumerate(selected):

        row_index = class_index * 3 + category_index

        filename = sample["filename"]
        image_path = IMAGE_DIR / filename
        mask_path = MASK_DIR / (Path(filename).stem + ".png")

        if not image_path.exists() or not mask_path.exists():
            print("Missing file:", filename)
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
            resized_image[None, ...],
            verbose=0
        )[0, ..., 0]

        predicted_mask = prediction >= THRESHOLD

        # Overlay:
        # Green = Ground Truth only
        # Red = Prediction only
        # Yellow = Overlap
        overlay = np.zeros((256, 256, 3), dtype=np.uint8)

        overlay[true_mask & ~predicted_mask] = [0, 255, 0]
        overlay[~true_mask & predicted_mask] = [255, 0, 0]
        overlay[true_mask & predicted_mask] = [255, 255, 0]

        axes[row_index, 0].imshow(resized_image)
        axes[row_index, 0].set_title(
            f"{code.upper()} - {categories[category_index]}\n"
            f"{filename}",
            fontsize=7
        )

        axes[row_index, 1].imshow(true_mask, cmap="gray")
        axes[row_index, 1].set_title("Ground Truth", fontsize=8)

        axes[row_index, 2].imshow(predicted_mask, cmap="gray")
        axes[row_index, 2].set_title("U-Net Prediction", fontsize=8)

        axes[row_index, 3].imshow(overlay)
        axes[row_index, 3].set_title(
            f"Comparison | Dice={sample['dice']:.4f}",
            fontsize=8
        )

        print(
            f"{code.upper()} {categories[category_index]}: "
            f"Dice={sample['dice']:.4f}, "
            f"IoU={sample['iou']:.4f}"
        )

for ax in axes.flat:
    ax.axis("off")

plt.suptitle(
    "BRISC Test Set - Best, Median and Worst Predictions",
    fontsize=15
)

plt.tight_layout(rect=[0, 0, 1, 0.99])
plt.savefig(OUTPUT_IMAGE, dpi=150, bbox_inches="tight")
plt.close()

print("\nVisualization saved:", OUTPUT_IMAGE)

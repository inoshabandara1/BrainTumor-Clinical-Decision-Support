
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

MODEL = "ai-model/brisc_unet_results/best_brisc_unet.keras"
CSV = "ai-model/brisc_splits/validation.csv"
OUT = Path("ai-model/brisc_unet_results/glioma_analysis")
OUT.mkdir(parents=True, exist_ok=True)

SIZE = (256, 256)
THRESHOLD = 0.3

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

model = tf.keras.models.load_model(MODEL, compile=False)
df = pd.read_csv(CSV)
df = df[df["class"] == "gl"].reset_index(drop=True)

results = []

print("Analyzing validation glioma samples:", len(df))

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

    prediction = model.predict(
        image[None, ...], verbose=0
    )[0, ..., 0] >= THRESHOLD

    intersection = np.logical_and(mask, prediction).sum()
    union = np.logical_or(mask, prediction).sum()

    dice = (
        2 * intersection + 1e-7
    ) / (
        mask.sum() + prediction.sum() + 1e-7
    )

    results.append({
        "filename": Path(row["image"]).name,
        "image": row["image"],
        "mask": row["mask"],
        "dice": dice,
        "true_pixels": int(mask.sum()),
        "predicted_pixels": int(prediction.sum()),
        "missed_pixels": int(
            np.logical_and(mask, ~prediction).sum()
        ),
        "extra_pixels": int(
            np.logical_and(~mask, prediction).sum()
        )
    })

    if (index + 1) % 50 == 0:
        print(f"Processed {index + 1}/{len(df)}")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "dice", ascending=True
)

results_df.to_csv(
    OUT / "glioma_failure_analysis.csv",
    index=False
)

print("\n========== GLIOMA ANALYSIS ==========")
print("Samples:", len(results_df))
print("Mean Dice:", round(results_df["dice"].mean(), 4))
print("\nWorst 10 cases:")
print(
    results_df[
        ["filename", "dice", "true_pixels",
         "predicted_pixels", "missed_pixels", "extra_pixels"]
    ].head(10).to_string(index=False)
)

# Visualize 8 worst validation cases
worst = results_df.head(8)

fig, axes = plt.subplots(8, 3, figsize=(12, 28))

for row_index, (_, item) in enumerate(worst.iterrows()):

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

    prediction = model.predict(
        image[None, ...], verbose=0
    )[0, ..., 0] >= THRESHOLD

    axes[row_index, 0].imshow(image)
    axes[row_index, 0].set_title("MRI")

    axes[row_index, 1].imshow(mask, cmap="gray")
    axes[row_index, 1].set_title("Ground Truth")

    axes[row_index, 2].imshow(prediction, cmap="gray")
    axes[row_index, 2].set_title(
        f"Prediction - Dice {item['dice']:.3f}"
    )

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = OUT / "glioma_worst_predictions.png"
plt.savefig(figure_path, dpi=120)
plt.close()

print("\nSaved CSV:", OUT / "glioma_failure_analysis.csv")
print("Saved visualization:", figure_path)
print("\nGLIOMA FAILURE ANALYSIS COMPLETED")

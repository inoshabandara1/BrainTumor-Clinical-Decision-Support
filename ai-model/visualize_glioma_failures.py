import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

MODEL_PATH = "ai-model/brisc_unet_results/best_brisc_unet.keras"
CSV_PATH = "ai-model/brisc_unet_results/glioma_analysis/glioma_failure_analysis.csv"

IMAGE_SIZE = (256, 256)
THRESHOLD = 0.3

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

df = pd.read_csv(CSV_PATH)

df["mask_area_pct"] = (
    df["true_pixels"] / (256 * 256) * 100
)

# Select four large Glioma cases with the lowest Dice
samples = (
    df[df["mask_area_pct"] > 5]
    .sort_values("dice")
    .head(4)
)

fig, axes = plt.subplots(4, 4, figsize=(16, 16))

for row, (_, sample) in enumerate(samples.iterrows()):

    image = np.array(
        Image.open(sample["image"]).convert("RGB")
    )

    mask = np.array(
        Image.open(sample["mask"]).convert("L")
    )

    resized_image = tf.image.resize(
        image, IMAGE_SIZE, method="bilinear"
    ).numpy() / 255.0

    resized_mask = tf.image.resize(
        mask[..., None], IMAGE_SIZE, method="nearest"
    ).numpy()[..., 0]

    true_mask = resized_mask >= 128

    prediction = model.predict(
        resized_image[None, ...],
        verbose=0
    )[0, ..., 0]

    predicted_mask = prediction >= THRESHOLD

    overlay = (resized_image * 255).astype(np.uint8)

    overlay[true_mask] = (
        0.5 * overlay[true_mask] +
        0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)

    overlay[predicted_mask] = (
        0.5 * overlay[predicted_mask] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[row, 0].imshow(resized_image)
    axes[row, 0].set_title("Original MRI")

    axes[row, 1].imshow(true_mask, cmap="gray")
    axes[row, 1].set_title("Ground Truth")

    axes[row, 2].imshow(predicted_mask, cmap="gray")
    axes[row, 2].set_title("U-Net Prediction")

    axes[row, 3].imshow(overlay)
    axes[row, 3].set_title("Overlay: GT Green / Pred Red")

    print(
        f"{sample['filename']} | "
        f"Dice: {sample['dice']:.4f} | "
        f"Mask area: {sample['mask_area_pct']:.2f}%"
    )

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output = "ai-model/brisc_unet_results/glioma_analysis/large_glioma_visualization.png"

plt.savefig(output, dpi=150, bbox_inches="tight")

print("\nVisualization saved:", output)

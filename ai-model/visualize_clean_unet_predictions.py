
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

MODEL_PATH = "ai-model/brisc_unet_clean_results/best_brisc_unet.keras"
CSV_PATH = "ai-model/brisc_splits_clean/validation.csv"

IMAGE_SIZE = (256, 256)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

df = pd.read_csv(CSV_PATH)

classes = ["gl", "me", "pi"]

fig, axes = plt.subplots(3, 4, figsize=(16, 12))

for row, code in enumerate(classes):

    sample = df[df["class"] == code].iloc[0]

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

    predicted_mask = prediction >= 0.3

    overlay = (resized_image * 255).astype(np.uint8)
    overlay[predicted_mask] = (
        0.5 * overlay[predicted_mask] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[row, 0].imshow(resized_image)
    axes[row, 0].set_title(f"{code.upper()} - MRI")

    axes[row, 1].imshow(true_mask, cmap="gray")
    axes[row, 1].set_title("Ground Truth")

    axes[row, 2].imshow(predicted_mask, cmap="gray")
    axes[row, 2].set_title("U-Net Prediction")

    axes[row, 3].imshow(overlay)
    axes[row, 3].set_title("Predicted Overlay")

    intersection = np.logical_and(
        true_mask, predicted_mask
    ).sum()

    dice = (
        2 * intersection + 1e-6
    ) / (
        true_mask.sum() + predicted_mask.sum() + 1e-6
    )

    print(f"{code.upper()} Dice: {dice:.4f}")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output = "ai-model/brisc_unet_clean_results/clean_prediction_visualization.png"

plt.savefig(output, dpi=150)

print("\nSaved:", output)

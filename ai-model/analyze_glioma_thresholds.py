import pandas as pd
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "ai-model/brisc_unet_results/best_brisc_unet.keras"
CSV_PATH = "ai-model/brisc_unet_results/glioma_analysis/glioma_failure_analysis.csv"

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
df = pd.read_csv(CSV_PATH)

df["area_pct"] = df["true_pixels"] / (256 * 256) * 100
samples = df[df["area_pct"] > 5].sort_values("dice").head(4)

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

for _, sample in samples.iterrows():

    image = np.array(
        Image.open(sample["image"]).convert("RGB")
    )

    mask = np.array(
        Image.open(sample["mask"]).convert("L")
    )

    image = tf.image.resize(
        image, (256, 256), method="bilinear"
    ).numpy() / 255.0

    mask = tf.image.resize(
        mask[..., None], (256, 256), method="nearest"
    ).numpy()[..., 0] >= 128

    prediction = model.predict(
        image[None, ...], verbose=0
    )[0, ..., 0]

    print("\n", sample["filename"])
    print("Ground Truth pixels:", mask.sum())
    print("Maximum probability:", round(float(prediction.max()), 4))
    print("Mean probability:", round(float(prediction.mean()), 4))

    for threshold in thresholds:
        pred = prediction >= threshold
        intersection = np.logical_and(mask, pred).sum()

        dice = (
            2 * intersection + 1e-6
        ) / (
            mask.sum() + pred.sum() + 1e-6
        )

        print(
            f"Threshold {threshold:.1f} | "
            f"Predicted pixels: {pred.sum():5d} | "
            f"Dice: {dice:.4f}"
        )

print("\nThreshold analysis completed!")

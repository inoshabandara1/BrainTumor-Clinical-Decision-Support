
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

csv_path = Path("ai-model/brisc_unet_results/glioma_analysis/glioma_failure_analysis.csv")
df = pd.read_csv(csv_path).head(6)

fig, axes = plt.subplots(6, 3, figsize=(12, 24))

for i, row in df.iterrows():

    image = np.array(
        Image.open(row["image"]).convert("RGB")
    )

    mask = np.array(
        Image.open(row["mask"]).convert("L")
    )

    binary = mask >= 128

    overlay = image.copy()
    overlay[binary] = (
        0.5 * overlay[binary] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("MRI")

    axes[i, 1].imshow(binary, cmap="gray")
    axes[i, 1].set_title("Ground Truth")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("MRI + Ground Truth")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()

output = "ai-model/brisc_unet_results/glioma_analysis/alignment_check.png"
plt.savefig(output, dpi=130)
plt.close()

print("Saved:", output)

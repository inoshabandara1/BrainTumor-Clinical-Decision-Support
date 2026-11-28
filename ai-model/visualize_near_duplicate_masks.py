
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

CSV_PATH = "ai-model/brisc_unet_clean_results/class_analysis/near_duplicate_audit.csv"
MASK_ROOT = Path("brisc-dataset/brisc2025/segmentation_task/train/masks")

OUTPUT = "ai-model/brisc_unet_clean_results/class_analysis/near_duplicate_masks_visual.png"

df = pd.read_csv(CSV_PATH)
pairs = df[df["hamming_distance"] == 0]

fig, axes = plt.subplots(len(pairs), 2, figsize=(10, 30))

for i, (_, row) in enumerate(pairs.iterrows()):
    names = [
        Path(row["train_image"]).stem,
        Path(row["validation_image"]).stem
    ]

    for j, name in enumerate(names):
        path = MASK_ROOT / f"{name}.png"
        axes[i, j].axis("off")

        if path.exists():
            mask = Image.open(path).convert("L")
            axes[i, j].imshow(mask, cmap="gray", vmin=0, vmax=255)
            axes[i, j].set_title(
                f"{name}\nOriginal size: {mask.size}",
                fontsize=7
            )
        else:
            axes[i, j].set_title(f"Missing: {name}")

plt.suptitle("Train vs Validation Ground Truth Masks", fontsize=13)
plt.tight_layout()
plt.savefig(OUTPUT, dpi=150, bbox_inches="tight")

print("Saved:", OUTPUT)

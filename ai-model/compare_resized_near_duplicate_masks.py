
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

CSV_PATH = Path(
    "ai-model/brisc_unet_clean_results/class_analysis/near_duplicate_audit.csv"
)

MASK_ROOT = Path(
    "brisc-dataset/brisc2025/segmentation_task/train/masks"
)

OUTPUT_DIR = Path(
    "ai-model/brisc_unet_clean_results/class_analysis"
)

CSV_OUTPUT = OUTPUT_DIR / "resized_mask_comparison.csv"
IMAGE_OUTPUT = OUTPUT_DIR / "resized_mask_difference_visual.png"

SIZE = (256, 256)
THRESHOLD = 128

df = pd.read_csv(CSV_PATH)
pairs = df[df["hamming_distance"] == 0]

results = []
visual_data = []

for _, row in pairs.iterrows():

    train_name = Path(row["train_image"]).stem
    val_name = Path(row["validation_image"]).stem

    train_path = MASK_ROOT / f"{train_name}.png"
    val_path = MASK_ROOT / f"{val_name}.png"

    if not train_path.exists() or not val_path.exists():
        print("Missing mask:", train_name, val_name)
        continue

    # Resize masks using nearest-neighbor interpolation
    mask1 = Image.open(train_path).convert("L").resize(
        SIZE, Image.Resampling.NEAREST
    )

    mask2 = Image.open(val_path).convert("L").resize(
        SIZE, Image.Resampling.NEAREST
    )

    mask1 = np.array(mask1) >= THRESHOLD
    mask2 = np.array(mask2) >= THRESHOLD

    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    iou = intersection / union if union else 1.0

    dice = (
        2 * intersection / (mask1.sum() + mask2.sum())
        if (mask1.sum() + mask2.sum()) else 1.0
    )

    area1 = mask1.mean() * 100
    area2 = mask2.mean() * 100

    results.append({
        "train_image": train_name,
        "validation_image": val_name,
        "mask_iou_256": round(float(iou), 5),
        "mask_dice_256": round(float(dice), 5),
        "train_area_percent": round(float(area1), 4),
        "validation_area_percent": round(float(area2), 4),
    })

    visual_data.append((
        train_name, val_name, mask1, mask2, iou
    ))

result_df = pd.DataFrame(results)
result_df.to_csv(CSV_OUTPUT, index=False)

print("\nRESIZED MASK COMPARISON")
print(result_df.to_string(index=False))
print("\nCompared pairs:", len(result_df))
print("Saved CSV:", CSV_OUTPUT)

# Create visual difference maps
fig, axes = plt.subplots(
    len(visual_data), 3,
    figsize=(12, max(10, len(visual_data) * 2.5))
)

if len(visual_data) == 1:
    axes = np.array([axes])

for i, (name1, name2, m1, m2, iou) in enumerate(visual_data):

    # Green = train only, Red = validation only,
    # Yellow = overlap
    overlay = np.zeros((256, 256, 3), dtype=np.uint8)
    overlay[m1 & ~m2] = [0, 255, 0]
    overlay[~m1 & m2] = [255, 0, 0]
    overlay[m1 & m2] = [255, 255, 0]

    axes[i, 0].imshow(m1, cmap="gray")
    axes[i, 0].set_title("TRAIN: " + name1, fontsize=7)

    axes[i, 1].imshow(m2, cmap="gray")
    axes[i, 1].set_title("VALIDATION: " + name2, fontsize=7)

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title(f"Difference / Overlap (IoU={iou:.3f})",
                         fontsize=8)

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.savefig(IMAGE_OUTPUT, dpi=150, bbox_inches="tight")
plt.close()

print("Saved visualization:", IMAGE_OUTPUT)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

BASE = Path("ai-model/brisc_unet_clean_results/class_analysis")

MRI_CSV = BASE / "zero_distance_similarity.csv"
MASK_CSV = BASE / "resized_mask_comparison.csv"

IMAGE_ROOT = Path("brisc-dataset/brisc2025/segmentation_task/train/images")
MASK_ROOT = Path("brisc-dataset/brisc2025/segmentation_task/train/masks")

OUTPUT = BASE / "high_similarity_mri_mask_overlays.png"

mri_df = pd.read_csv(MRI_CSV)
mask_df = pd.read_csv(MASK_CSV)

# Normalize filenames by removing extensions
mri_df["train_key"] = mri_df["train_image"].apply(
    lambda x: Path(x).stem
)
mri_df["val_key"] = mri_df["validation_image"].apply(
    lambda x: Path(x).stem
)

mask_df["train_key"] = mask_df["train_image"].apply(
    lambda x: Path(x).stem
)
mask_df["val_key"] = mask_df["validation_image"].apply(
    lambda x: Path(x).stem
)

df = pd.merge(
    mri_df,
    mask_df,
    on=["train_key", "val_key"],
    suffixes=("_mri", "_mask")
)

selected = df[
    (df["ssim"] > 0.90) &
    (df["mask_iou_256"] > 0.90)
].copy()

print("Selected pairs:", len(selected))

if selected.empty:
    print("No pairs passed the similarity thresholds.")
    raise SystemExit

fig, axes = plt.subplots(
    len(selected), 3,
    figsize=(13, max(8, len(selected) * 3.2))
)

if len(selected) == 1:
    axes = np.array([axes])

for i, (_, row) in enumerate(selected.iterrows()):

    train_name = row["train_key"]
    val_name = row["val_key"]

    train_img_path = IMAGE_ROOT / f"{train_name}.jpg"
    val_img_path = IMAGE_ROOT / f"{val_name}.jpg"

    train_mask_path = MASK_ROOT / f"{train_name}.png"
    val_mask_path = MASK_ROOT / f"{val_name}.png"

    paths = [
        train_img_path, val_img_path,
        train_mask_path, val_mask_path
    ]

    if not all(p.exists() for p in paths):
        print("Missing file:", train_name, val_name)
        continue

    train_mri = np.array(
        Image.open(train_img_path).convert("L").resize(
            (256, 256), Image.Resampling.BILINEAR
        )
    )

    val_mri = np.array(
        Image.open(val_img_path).convert("L").resize(
            (256, 256), Image.Resampling.BILINEAR
        )
    )

    train_mask = np.array(
        Image.open(train_mask_path).convert("L").resize(
            (256, 256), Image.Resampling.NEAREST
        )
    ) >= 128

    val_mask = np.array(
        Image.open(val_mask_path).convert("L").resize(
            (256, 256), Image.Resampling.NEAREST
        )
    ) >= 128

    axes[i, 0].imshow(train_mri, cmap="gray")
    axes[i, 0].contour(
        train_mask.astype(float),
        levels=[0.5], colors=["lime"], linewidths=1
    )
    axes[i, 0].set_title("TRAIN: " + train_name, fontsize=7)

    axes[i, 1].imshow(val_mri, cmap="gray")
    axes[i, 1].contour(
        val_mask.astype(float),
        levels=[0.5], colors=["lime"], linewidths=1
    )
    axes[i, 1].set_title("VALIDATION: " + val_name, fontsize=7)

    overlay = np.zeros((256, 256, 3), dtype=np.uint8)
    overlay[train_mask & ~val_mask] = [0, 255, 0]
    overlay[~train_mask & val_mask] = [255, 0, 0]
    overlay[train_mask & val_mask] = [255, 255, 0]

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title(
        f"Mask IoU={row['mask_iou_256']:.3f} | "
        f"MRI SSIM={row['ssim']:.3f}",
        fontsize=8
    )

    for ax in axes[i]:
        ax.axis("off")

plt.suptitle("High Similarity MRI and Ground Truth Comparison")
plt.tight_layout()
plt.savefig(OUTPUT, dpi=160, bbox_inches="tight")
plt.close()

print("\nSelected pairs:")
print(selected[
    ["train_key", "val_key", "ssim", "mask_iou_256"]
].to_string(index=False))

print("\nSaved:", OUTPUT)

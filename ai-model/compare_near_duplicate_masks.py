
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from skimage.metrics import structural_similarity

CSV_PATH = Path(
    "ai-model/brisc_unet_clean_results/class_analysis/near_duplicate_audit.csv"
)

MASK_ROOT = Path(
    "brisc-dataset/brisc2025/segmentation_task/train/masks"
)

OUTPUT_PATH = Path(
    "ai-model/brisc_unet_clean_results/class_analysis/"
    "zero_distance_mask_comparison.csv"
)

df = pd.read_csv(CSV_PATH)
pairs = df[df["hamming_distance"] == 0].copy()

results = []

for _, row in pairs.iterrows():
    train_name = Path(row["train_image"]).stem + ".png"
    val_name = Path(row["validation_image"]).stem + ".png"

    train_mask_path = MASK_ROOT / train_name
    val_mask_path = MASK_ROOT / val_name

    if not train_mask_path.exists() or not val_mask_path.exists():
        print("Missing mask:", train_name, val_name)
        continue

    mask1 = np.array(
        Image.open(train_mask_path).convert("L")
    )
    mask2 = np.array(
        Image.open(val_mask_path).convert("L")
    )

    if mask1.shape != mask2.shape:
        print("Dimension mismatch:", train_name, val_name)
        continue

    # Provisional binary threshold used in our BRISC pipeline
    binary1 = mask1 >= 128
    binary2 = mask2 >= 128

    intersection = np.logical_and(binary1, binary2).sum()
    union = np.logical_or(binary1, binary2).sum()

    iou = intersection / union if union > 0 else 1.0

    mask_ssim = structural_similarity(
        mask1, mask2, data_range=255
    )

    pixel_difference = np.mean(
        np.abs(mask1.astype(np.float32) - mask2.astype(np.float32))
    )

    results.append({
        "train_image": Path(row["train_image"]).name,
        "validation_image": Path(row["validation_image"]).name,
        "mask_ssim": round(float(mask_ssim), 5),
        "mask_iou": round(float(iou), 5),
        "mask_pixel_mae": round(float(pixel_difference), 3),
        "train_foreground_pixels": int(binary1.sum()),
        "validation_foreground_pixels": int(binary2.sum())
    })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT_PATH, index=False)

print("\nMASK COMPARISON RESULTS")
print(result_df.to_string(index=False))

print("\nCompared pairs:", len(result_df))
print("Saved:", OUTPUT_PATH)

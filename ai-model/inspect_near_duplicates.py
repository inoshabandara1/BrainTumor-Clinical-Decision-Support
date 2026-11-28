import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

csv_path = "ai-model/brisc_unet_clean_results/class_analysis/near_duplicate_audit.csv"

df = pd.read_csv(csv_path)

# Inspect only exact perceptual hash matches
candidates = df[df["hamming_distance"] == 0]

print("Zero-distance pairs:", len(candidates))

if candidates.empty:
    print("No zero-distance pairs found.")
    raise SystemExit

fig, axes = plt.subplots(
    len(candidates), 2,
    figsize=(10, max(5, len(candidates) * 2.5))
)

if len(candidates) == 1:
    axes = [axes]

for i, (_, row) in enumerate(candidates.iterrows()):

    train_img = Image.open(row["train_image"]).convert("RGB")
    val_img = Image.open(row["validation_image"]).convert("RGB")

    axes[i][0].imshow(train_img)
    axes[i][0].set_title(
        "TRAIN: " + Path(row["train_image"]).name,
        fontsize=7
    )
    axes[i][0].axis("off")

    axes[i][1].imshow(val_img)
    axes[i][1].set_title(
        "VALIDATION: " + Path(row["validation_image"]).name,
        fontsize=7
    )
    axes[i][1].axis("off")

plt.suptitle(
    "Near-Duplicate Candidates (pHash Distance = 0)",
    fontsize=12
)

plt.tight_layout()

output = (
    "ai-model/brisc_unet_clean_results/"
    "class_analysis/zero_distance_comparison.png"
)

plt.savefig(output, dpi=150, bbox_inches="tight")
print("\nSaved:", output)

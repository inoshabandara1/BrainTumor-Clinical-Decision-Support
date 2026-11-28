from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path("brisc-dataset/brisc2025/segmentation_task")

image_dir = BASE / "train/images"
mask_dir = BASE / "train/masks"

# Collect matching image-mask pairs
records = []

for image_path in sorted(image_dir.glob("*.jpg")):
    mask_path = mask_dir / (image_path.stem + ".png")

    if mask_path.exists():
        records.append({
            "image": str(image_path),
            "mask": str(mask_path),
            "class": image_path.stem.split("_")[3]
        })

df = pd.DataFrame(records)

# Stratified 80/20 split
train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["class"]
)

output_dir = Path("ai-model/brisc_splits")
output_dir.mkdir(exist_ok=True)

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)

print("========== DATASET SPLIT ==========")
print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))

print("\nTraining class distribution:")
print(train_df["class"].value_counts())

print("\nValidation class distribution:")
print(val_df["class"].value_counts())

print("\nSaved:")
print(output_dir / "train.csv")
print(output_dir / "validation.csv")

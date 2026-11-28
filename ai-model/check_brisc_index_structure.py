
import pandas as pd

PATH = "brisc-dataset/brisc2025/manifest.csv"

df = pd.read_csv(PATH)

images = df[
    (df["task"] == "segmentation") &
    (~df["is_mask"].astype(bool))
].copy()

for split in ["train", "test"]:
    subset = images[images["split"] == split]

    print(f"\n{split.upper()} SUMMARY")
    print("Minimum index:", subset["index"].min())
    print("Maximum index:", subset["index"].max())
    print("Unique indexes:", subset["index"].nunique())

    print("\nTumor class distribution:")
    print(subset["tumor_code"].value_counts().to_string())

    print("\nPlane distribution:")
    print(subset["plane_code"].value_counts().to_string())

# Check whether indexes are repeated within each split
print("\nDuplicate indexes within each split:")

for split in ["train", "test"]:
    subset = images[images["split"] == split]
    duplicates = subset["index"].duplicated().sum()
    print(split, ":", duplicates)

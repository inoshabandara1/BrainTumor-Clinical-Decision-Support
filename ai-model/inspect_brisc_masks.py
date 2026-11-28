from pathlib import Path
import numpy as np
from PIL import Image

print("========== BRISC MASK INSPECTION ==========")

dataset_path = Path("brisc-dataset/brisc2025/segmentation_task")

for split in ["train", "test"]:

    mask_dir = dataset_path / split / "masks"
    masks = sorted(mask_dir.glob("*.png"))

    print(f"\n{split.upper()} MASK ANALYSIS")
    print("Total masks:", len(masks))

    for mask_path in masks[:5]:

        mask = np.array(Image.open(mask_path).convert("L"))

        unique_values = np.unique(mask)

        foreground = np.sum(mask >= 128)
        percentage = (foreground / mask.size) * 100

        print("\nFile:", mask_path.name)
        print("Shape:", mask.shape)
        print("Unique values:", unique_values)
        print("Foreground pixels:", foreground)
        print("Foreground percentage:", round(percentage, 4), "%")

print("\n========== INSPECTION COMPLETED ==========")

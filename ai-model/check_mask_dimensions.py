
import pandas as pd
from PIL import Image
from pathlib import Path

CSV_PATH = "ai-model/brisc_unet_clean_results/class_analysis/near_duplicate_audit.csv"
MASK_ROOT = Path("brisc-dataset/brisc2025/segmentation_task/train/masks")

df = pd.read_csv(CSV_PATH)
pairs = df[df["hamming_distance"] == 0]

for _, row in pairs.iterrows():
    train_name = Path(row["train_image"]).stem
    val_name = Path(row["validation_image"]).stem

    train_mask = MASK_ROOT / f"{train_name}.png"
    val_mask = MASK_ROOT / f"{val_name}.png"

    print("\nPAIR:")
    print(train_name, "<->", val_name)

    for path in [train_mask, val_mask]:
        if path.exists():
            with Image.open(path) as img:
                print(path.name, "Size:", img.size)
        else:
            print("MISSING:", path)

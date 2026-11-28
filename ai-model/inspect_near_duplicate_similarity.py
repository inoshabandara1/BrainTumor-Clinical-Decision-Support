
import pandas as pd
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
from pathlib import Path

CSV_PATH = "ai-model/brisc_unet_clean_results/class_analysis/near_duplicate_audit.csv"
OUTPUT_PATH = "ai-model/brisc_unet_clean_results/class_analysis/zero_distance_similarity.csv"

df = pd.read_csv(CSV_PATH)
pairs = df[df["hamming_distance"] == 0].copy()

results = []

for _, row in pairs.iterrows():
    img1 = np.array(
        Image.open(row["train_image"]).convert("L").resize((512, 512))
    )
    img2 = np.array(
        Image.open(row["validation_image"]).convert("L").resize((512, 512))
    )

    ssim = structural_similarity(img1, img2, data_range=255)
    mae = np.mean(np.abs(
        img1.astype(np.float32) - img2.astype(np.float32)
    ))

    results.append({
        "train_image": Path(row["train_image"]).name,
        "validation_image": Path(row["validation_image"]).name,
        "phash_distance": row["hamming_distance"],
        "ssim": round(float(ssim), 5),
        "pixel_mae": round(float(mae), 3)
    })

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT_PATH, index=False)

print("\nSSIM AND PIXEL DIFFERENCE RESULTS")
print(result_df.to_string(index=False))
print("\nSaved:", OUTPUT_PATH)

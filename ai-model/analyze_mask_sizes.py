import pandas as pd
import numpy as np
from PIL import Image

df = pd.read_csv("ai-model/brisc_splits/train.csv")

results = []

for _, row in df.iterrows():

    mask = np.array(
        Image.open(row["mask"]).convert("L")
    )

    pixels = np.sum(mask >= 128)
    area_pct = 100 * pixels / mask.size

    results.append({
        "class": row["class"],
        "area_pct": area_pct,
        "pixels": pixels
    })

result = pd.DataFrame(results)

print("\n========== TUMOR MASK SIZE ANALYSIS ==========")

print(
    result.groupby("class")["area_pct"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(3)
)

print("\n========== SMALL MASK COUNTS (<0.5%) ==========")

result["small"] = result["area_pct"] < 0.5

print(result.groupby("class")["small"].sum())

print("\nAnalysis completed!")

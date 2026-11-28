
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("ai-model/brisc_unet_clean_results")
INPUT = BASE / "test_metrics.csv"

df = pd.read_csv(INPUT)

class_names = {
    "gl": "Glioma",
    "me": "Meningioma",
    "pi": "Pituitary"
}

summary = df.groupby("class").agg(
    Dice=("dice", "mean"),
    IoU=("iou", "mean")
).reset_index()

summary["Tumor Class"] = summary["class"].map(class_names)

print("\nCLASS-WISE TEST PERFORMANCE")
print(summary[["Tumor Class", "Dice", "IoU"]].to_string(index=False))

# Grouped bar chart
x = np.arange(len(summary))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

bars1 = ax.bar(
    x - width / 2,
    summary["Dice"],
    width,
    label="Dice"
)

bars2 = ax.bar(
    x + width / 2,
    summary["IoU"],
    width,
    label="IoU"
)

ax.set_title("Class-wise Segmentation Performance")
ax.set_xlabel("Tumor Class")
ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(summary["Tumor Class"])
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.3)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

plt.tight_layout()

OUTPUT = BASE / "classwise_dice_iou_comparison.png"
plt.savefig(OUTPUT, dpi=300)
plt.close()

print(f"\nGraph saved: {OUTPUT}")

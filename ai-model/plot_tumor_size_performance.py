
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("ai-model/brisc_unet_clean_results")
INPUT = BASE / "test_analysis" / "test_tumor_size_summary.csv"

df = pd.read_csv(INPUT)

class_names = {
    "gl": "Glioma",
    "me": "Meningioma",
    "pi": "Pituitary"
}

plt.figure(figsize=(10, 6))
size_order = ["<0.5%", "0.5-1%", "1-2%", "2-5%", ">5%"]

df["tumor_size_group"] = pd.Categorical(
    df["tumor_size_group"],
    categories=size_order,
    ordered=True
)

for code, name in class_names.items():
    subset = df[df["class"] == code].copy()

    plt.plot(
       subset["tumor_size_group"],
        subset["mean_dice"],
        marker="o",
        linewidth=2,
        label=name
    )

plt.title("Tumor Size vs Segmentation Performance")
plt.xlabel("Tumor Size Group")
plt.ylabel("Mean Dice Coefficient")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

output = BASE / "tumor_size_vs_dice.png"
plt.savefig(output, dpi=300)
plt.close()

print("Tumor size graph saved:", output)

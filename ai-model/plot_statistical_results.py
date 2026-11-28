
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("ai-model/brisc_unet_clean_results")
TEST = BASE / "test_analysis"

kw = pd.read_csv(TEST / "test_size_kruskal_results.csv")
sp = pd.read_csv(TEST / "test_size_spearman_results.csv")

names = {
    "gl": "Glioma",
    "me": "Meningioma",
    "pi": "Pituitary"
}

kw["Tumor Class"] = kw["class"].map(names)
sp["Tumor Class"] = sp["class"].map(names)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Kruskal-Wallis p-values
axes[0].bar(kw["Tumor Class"], kw["p_value"])
axes[0].axhline(0.05, linestyle="--", label="p = 0.05")
axes[0].set_title("Kruskal-Wallis Test")
axes[0].set_ylabel("P-value")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

# Spearman correlations
axes[1].bar(sp["Tumor Class"], sp["spearman_rho"])
axes[1].axhline(0, linestyle="-")
axes[1].set_title("Spearman Correlation")
axes[1].set_ylabel("Spearman Correlation (rho)")
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()

output = BASE / "statistical_results.png"
plt.savefig(output, dpi=300)
plt.close()

print("Statistical graph saved:", output)

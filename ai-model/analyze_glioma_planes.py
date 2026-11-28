import pandas as pd

path = "ai-model/brisc_unet_results/glioma_analysis/glioma_failure_analysis.csv"
df = pd.read_csv(path)

df["plane"] = df["filename"].str.extract(r"_gl_(ax|co|sa)_")
df["mask_area_pct"] = df["true_pixels"] / (256 * 256) * 100

df["size_group"] = pd.cut(
    df["mask_area_pct"],
    bins=[0, 0.5, 1, 2, 5, 100],
    labels=["<0.5%", "0.5-1%", "1-2%", "2-5%", ">5%"]
)

print("\n========== GLIOMA DICE BY TUMOR SIZE ==========")
print(
    df.groupby("size_group", observed=False)["dice"]
    .agg(["count", "mean", "median"])
    .round(4)
)

print("\nAnalysis completed!")

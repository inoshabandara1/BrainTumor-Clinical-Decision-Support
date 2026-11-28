
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("ai-model/brisc_unet_clean_results")
ANALYSIS_DIR = BASE / "test_analysis"

FP_FN_PATH = ANALYSIS_DIR / "test_fp_fn_individual.csv"
METRICS_PATH = BASE / "test_metrics.csv"

OUTPUT_PATH = ANALYSIS_DIR / "test_tumor_size_analysis.csv"
SUMMARY_PATH = ANALYSIS_DIR / "test_tumor_size_summary.csv"

IMAGE_PIXELS = 256 * 256

# Load existing test results
fp_fn = pd.read_csv(FP_FN_PATH)
metrics = pd.read_csv(METRICS_PATH)

df = pd.merge(
    fp_fn,
    metrics[["filename", "dice", "iou"]],
    on="filename",
    how="inner",
    validate="one_to_one"
)

# Calculate actual ground-truth tumor size
df["true_pixels"] = df["TP"] + df["FN"]

df["tumor_area_percent"] = (
    df["true_pixels"] / IMAGE_PIXELS
) * 100

# Define tumor-size groups
bins = [0, 0.5, 1, 2, 5, np.inf]

labels = [
    "<0.5%",
    "0.5-1%",
    "1-2%",
    "2-5%",
    ">5%"
]

df["tumor_size_group"] = pd.cut(
    df["tumor_area_percent"],
    bins=bins,
    labels=labels,
    right=False
)

# Save individual image analysis
df.to_csv(OUTPUT_PATH, index=False)

# Class-wise size analysis
summary = df.groupby(
    ["class", "tumor_size_group"],
    observed=True
).agg(
    samples=("filename", "count"),
    mean_tumor_area=("tumor_area_percent", "mean"),
    mean_dice=("dice", "mean"),
    median_dice=("dice", "median"),
    mean_iou=("iou", "mean"),
    mean_precision=("precision", "mean"),
    mean_recall=("recall", "mean"),
    mean_fpr=("FPR", "mean"),
    mean_fnr=("FNR", "mean")
).reset_index()

summary.to_csv(SUMMARY_PATH, index=False)

print("\n========== TEST TUMOR SIZE ANALYSIS ==========")

print(
    summary.round(4).to_string(index=False)
)

print("\nTotal test samples:", len(df))
print("\nSaved individual results:", OUTPUT_PATH)
print("Saved summary:", SUMMARY_PATH)

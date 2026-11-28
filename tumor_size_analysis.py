import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "ai-model/brisc/evaluation/gl_probability_analysis.csv"
OUTPUT = ROOT / "ai-model/brisc/evaluation/tumor_size_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(f"CSV not found: {INPUT}")

df = pd.read_csv(INPUT)
df.columns = df.columns.str.lower().str.strip()

required = ["image", "dice", "tp", "fp", "fn", "predicted_pixels"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing CSV columns: {missing}")

# Ground-truth tumor size
df["gt_pixels"] = df["tp"] + df["fn"]

# Calculate IoU per image
denominator = df["tp"] + df["fp"] + df["fn"]
df["iou"] = (df["tp"] / denominator.replace(0, float("nan"))).fillna(0)

# Divide samples into three approximately equal groups
ranked_size = df["gt_pixels"].rank(method="first")
df["tumor_size"] = pd.qcut(
    ranked_size,
    q=3,
    labels=["Small", "Medium", "Large"]
)

# Extract MRI orientation
df["orientation"] = df["image"].str.extract(r"_gl_(ax|sa|co)_")[0]

# Overall tumor-size analysis
summary = df.groupby("tumor_size", observed=False).agg(
    samples=("image", "count"),
    min_gt_pixels=("gt_pixels", "min"),
    max_gt_pixels=("gt_pixels", "max"),
    mean_gt_pixels=("gt_pixels", "mean"),
    mean_dice=("dice", "mean"),
    mean_iou=("iou", "mean"),
    total_tp=("tp", "sum"),
    total_fp=("fp", "sum"),
    total_fn=("fn", "sum"),
    zero_tp_samples=("tp", lambda x: (x == 0).sum()),
    empty_predictions=("predicted_pixels", lambda x: (x == 0).sum())
)

summary["pixel_dice"] = (
    2 * summary["total_tp"] /
    (2 * summary["total_tp"] + summary["total_fp"] +
     summary["total_fn"] + 1e-8)
)

summary["pixel_iou"] = (
    summary["total_tp"] /
    (summary["total_tp"] + summary["total_fp"] +
     summary["total_fn"] + 1e-8)
)

print("\n" + "=" * 75)
print("GL TEST - TUMOR SIZE VS SEGMENTATION PERFORMANCE")
print("=" * 75)
print(summary.round(4).to_string())

# Tumor size performance by orientation
orientation_summary = df.groupby(
    ["tumor_size", "orientation"], observed=False
).agg(
    samples=("image", "count"),
    mean_dice=("dice", "mean"),
    mean_iou=("iou", "mean"),
    zero_tp_samples=("tp", lambda x: (x == 0).sum())
)

print("\n" + "=" * 75)
print("TUMOR SIZE VS ORIENTATION ANALYSIS")
print("=" * 75)
print(orientation_summary.round(4).to_string())

# Save detailed results
df.to_csv(OUTPUT / "tumor_size_sample_details.csv", index=False)
summary.to_csv(OUTPUT / "tumor_size_summary.csv")
orientation_summary.to_csv(OUTPUT / "tumor_size_orientation_summary.csv")

print("\nFiles saved in:", OUTPUT)
print("\nTUMOR SIZE ANALYSIS COMPLETED")

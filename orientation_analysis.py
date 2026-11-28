import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILES = {
    "Training": ROOT / "ai-model/brisc/evaluation/gl_training_analysis/gl_training_analysis.csv",
    "Testing": ROOT / "ai-model/brisc/evaluation/gl_probability_analysis.csv"
}

for name, csv_path in FILES.items():
    print("\n" + "=" * 60)
    print(f"{name} GL ORIENTATION ANALYSIS")
    print("=" * 60)

    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        continue

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.lower().str.strip()

    df["orientation"] = df["image"].str.extract(r"_gl_(ax|sa|co)_")[0]
    df["calculated_iou"] = (
        df["tp"] / (df["tp"] + df["fp"] + df["fn"]).replace(0, float("nan"))
    ).fillna(0)

    summary = df.groupby("orientation").agg(
        samples=("image", "count"),
        mean_dice=("dice", "mean"),
        mean_iou=("calculated_iou", "mean"),
        total_tp=("tp", "sum"),
        total_fp=("fp", "sum"),
        total_fn=("fn", "sum"),
        zero_tp_samples=("tp", lambda x: (x == 0).sum()),
        empty_predictions=("predicted_pixels", lambda x: (x == 0).sum())
    )

    summary["pixel_dice"] = (
        2 * summary["total_tp"] /
        (2 * summary["total_tp"] + summary["total_fp"] + summary["total_fn"] + 1e-8)
    )

    summary["pixel_iou"] = (
        summary["total_tp"] /
        (summary["total_tp"] + summary["total_fp"] + summary["total_fn"] + 1e-8)
    )

    print(summary.round(4).to_string())

print("\nORIENTATION ANALYSIS COMPLETED")

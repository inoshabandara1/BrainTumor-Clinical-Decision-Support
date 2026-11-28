from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

CSV_PATH = (
    ROOT / "ai-model" / "brisc" / "evaluation"
    / "final_test_threshold_075" / "per_image_results.csv"
)

OUTPUT_DIR = (
    ROOT / "ai-model" / "brisc" / "evaluation"
    / "final_test_threshold_075" / "detailed_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

print("\nFINAL TEST DATASET")
print("=" * 65)
print("Total images:", len(df))
print("\nClass distribution:")
print(df["class"].value_counts())

print("\nCLASS-WISE PER-IMAGE ANALYSIS")
print("=" * 90)

summary = df.groupby("class").agg(
    samples=("dice", "count"),
    mean_dice=("dice", "mean"),
    median_dice=("dice", "median"),
    std_dice=("dice", "std"),
    mean_iou=("iou", "mean"),
    mean_precision=("precision", "mean"),
    mean_recall=("recall", "mean"),
    zero_dice=("dice", lambda x: (x == 0).sum()),
    dice_below_05=("dice", lambda x: (x < 0.5).sum())
).reset_index()

print(summary.round(4).to_string(index=False))

summary.to_csv(
    OUTPUT_DIR / "test_classwise_per_image_summary.csv",
    index=False
)

print("\nWORST 15 TEST SAMPLES")
print("=" * 90)

worst = df.sort_values("dice", ascending=True).head(15)

print(
    worst[
        ["image", "class", "dice", "iou", "precision", "recall"]
    ].round(4).to_string(index=False)
)

worst.to_csv(
    OUTPUT_DIR / "worst_15_test_samples.csv",
    index=False
)

print("\nBEST 10 TEST SAMPLES")
print("=" * 90)

best = df.sort_values("dice", ascending=False).head(10)

print(
    best[
        ["image", "class", "dice", "iou", "precision", "recall"]
    ].round(4).to_string(index=False)
)

best.to_csv(
    OUTPUT_DIR / "best_10_test_samples.csv",
    index=False
)

print("\nSaved analysis files:")
print(OUTPUT_DIR)
print("\nPER-IMAGE TEST ANALYSIS COMPLETED")

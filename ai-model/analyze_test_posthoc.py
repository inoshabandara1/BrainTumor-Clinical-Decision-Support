
from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from itertools import combinations

BASE = Path("ai-model/brisc_unet_clean_results/test_analysis")
INPUT = BASE / "test_tumor_size_analysis.csv"
OUTPUT = BASE / "test_posthoc_results.csv"

df = pd.read_csv(INPUT)

SIZE_ORDER = [
    "<0.5%",
    "0.5-1%",
    "1-2%",
    "2-5%",
    ">5%"
]

results = []

for class_code in ["me", "pi"]:

    class_df = df[df["class"] == class_code]

    groups = [
        group for group in SIZE_ORDER
        if len(class_df[class_df["tumor_size_group"] == group]) > 0
    ]

    print(f"\n========== {class_code.upper()} ==========")

    p_values = []

    for group_a, group_b in combinations(groups, 2):

        scores_a = class_df[
            class_df["tumor_size_group"] == group_a
        ]["dice"].dropna()

        scores_b = class_df[
            class_df["tumor_size_group"] == group_b
        ]["dice"].dropna()

        if len(scores_a) == 0 or len(scores_b) == 0:
            continue

        statistic, p_value = mannwhitneyu(
            scores_a,
            scores_b,
            alternative="two-sided"
        )

        p_values.append(p_value)

        results.append({
            "class": class_code,
            "group_1": group_a,
            "group_2": group_b,
            "n_group_1": len(scores_a),
            "n_group_2": len(scores_b),
            "median_dice_1": scores_a.median(),
            "median_dice_2": scores_b.median(),
            "U_statistic": statistic,
            "p_raw": p_value
        })

    # Holm correction separately within each class
    adjusted = multipletests(p_values, method="holm")[1]

    for i, adjusted_p in enumerate(adjusted):
        results[-len(p_values) + i]["p_holm"] = adjusted_p
        results[-len(p_values) + i]["significant_0.05"] = (
            adjusted_p < 0.05
        )

output_df = pd.DataFrame(results)

output_df.to_csv(OUTPUT, index=False)

print("\n========== POST-HOC RESULTS ==========")
print(output_df.to_string(index=False))

print(f"\nSaved results: {OUTPUT}")


from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

BASE = Path("ai-model/brisc_unet_clean_results/test_analysis")

INPUT = BASE / "test_tumor_size_analysis.csv"
POSTHOC = BASE / "test_posthoc_results.csv"
OUTPUT = BASE / "test_cliffs_delta_results.csv"

df = pd.read_csv(INPUT)
posthoc = pd.read_csv(POSTHOC)

SIZE_ORDER = [
    "<0.5%",
    "0.5-1%",
    "1-2%",
    "2-5%",
    ">5%"
]


def cliffs_delta(x, y):
    x = np.asarray(x)
    y = np.asarray(y)

    comparisons = x[:, None] - y[None, :]

    greater = np.sum(comparisons > 0)
    smaller = np.sum(comparisons < 0)

    return (greater - smaller) / (len(x) * len(y))


def interpret_effect(delta):
    magnitude = abs(delta)

    if magnitude < 0.147:
        return "Negligible"
    elif magnitude < 0.33:
        return "Small"
    elif magnitude < 0.474:
        return "Medium"
    else:
        return "Large"


results = []

for class_code in ["me", "pi"]:

    class_df = df[df["class"] == class_code]

    groups = [
        group for group in SIZE_ORDER
        if len(class_df[
            class_df["tumor_size_group"] == group
        ]) > 0
    ]

    for group_a, group_b in combinations(groups, 2):

        x = class_df[
            class_df["tumor_size_group"] == group_a
        ]["dice"].dropna().values

        y = class_df[
            class_df["tumor_size_group"] == group_b
        ]["dice"].dropna().values

        delta = cliffs_delta(x, y)

        # Find corresponding Holm-adjusted p-value
        match = posthoc[
            (posthoc["class"] == class_code) &
            (posthoc["group_1"] == group_a) &
            (posthoc["group_2"] == group_b)
        ]

        p_holm = match["p_holm"].iloc[0]

        results.append({
            "class": class_code,
            "group_1": group_a,
            "group_2": group_b,
            "n_group_1": len(x),
            "n_group_2": len(y),
            "median_dice_1": np.median(x),
            "median_dice_2": np.median(y),
            "cliffs_delta": delta,
            "effect_magnitude": interpret_effect(delta),
            "p_holm": p_holm,
            "significant_0.05": p_holm < 0.05
        })


result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False)

print("\n========== CLIFF'S DELTA EFFECT SIZE ==========")
print(result_df.to_string(index=False))

print(f"\nSaved results: {OUTPUT}")

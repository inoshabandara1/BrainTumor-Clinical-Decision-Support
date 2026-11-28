import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from itertools import combinations

# Load validation results
path = "ai-model/brisc_unet_clean_results/class_analysis/all_classes_failure_analysis.csv"
df = pd.read_csv(path)

df["plane"] = df["filename"].str.extract(r"_(ax|co|sa)_t1\.jpg$")

# Cliff's Delta:
# Positive = first plane tends to have higher Dice
# Negative = second plane tends to have higher Dice

def cliffs_delta(a, b):
    u, _ = mannwhitneyu(a, b, alternative="two-sided")
    return (2 * u / (len(a) * len(b))) - 1


def bootstrap_ci(a, b, iterations=3000, seed=42):
    rng = np.random.default_rng(seed)
    values = []

    for _ in range(iterations):
        sample_a = rng.choice(a, size=len(a), replace=True)
        sample_b = rng.choice(b, size=len(b), replace=True)

        values.append(cliffs_delta(sample_a, sample_b))

    lower, upper = np.percentile(values, [2.5, 97.5])
    return lower, upper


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

print("\n========== EFFECT SIZE ANALYSIS ==========")

for cls in ["gl", "me", "pi"]:

    subset = df[df["class"] == cls]

    for p1, p2 in combinations(["ax", "co", "sa"], 2):

        a = subset[subset["plane"] == p1]["dice"].dropna().to_numpy()
        b = subset[subset["plane"] == p2]["dice"].dropna().to_numpy()

        delta = cliffs_delta(a, b)

        lower, upper = bootstrap_ci(
            a, b,
            iterations=3000,
            seed=42
        )

        effect = interpret_effect(delta)

        results.append({
            "class": cls.upper(),
            "comparison": f"{p1.upper()} vs {p2.upper()}",
            "cliffs_delta": delta,
            "ci_lower": lower,
            "ci_upper": upper,
            "effect": effect
        })

        print(
            f"\n{cls.upper()} | {p1.upper()} vs {p2.upper()}"
            f"\nCliff's Delta: {delta:.4f}"
            f"\n95% CI: [{lower:.4f}, {upper:.4f}]"
            f"\nEffect: {effect}"
        )

# Save results
output = pd.DataFrame(results)

save_path = (
    "ai-model/brisc_unet_clean_results/"
    "class_analysis/effect_size_analysis.csv"
)

output.to_csv(save_path, index=False)

print("\nSaved:", save_path)
print("\nEffect size analysis completed!")

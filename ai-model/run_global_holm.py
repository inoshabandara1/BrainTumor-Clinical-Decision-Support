import pandas as pd
from scipy.stats import mannwhitneyu
from itertools import combinations

path = "ai-model/brisc_unet_clean_results/class_analysis/all_classes_failure_analysis.csv"
df = pd.read_csv(path)

df["plane"] = df["filename"].str.extract(r"_(ax|co|sa)_t1\.jpg$")

results = []

for cls in ["gl", "me", "pi"]:
    sub = df[df["class"] == cls]

    for p1, p2 in combinations(["ax", "co", "sa"], 2):
        a = sub[sub["plane"] == p1]["dice"].dropna()
        b = sub[sub["plane"] == p2]["dice"].dropna()

        u, p = mannwhitneyu(a, b, alternative="two-sided")
        results.append([cls, p1, p2, p])

p_values = [r[3] for r in results]
m = len(p_values)
order = sorted(range(m), key=lambda i: p_values[i])

adjusted = [0.0] * m
running_max = 0.0

for rank, idx in enumerate(order):
    value = (m - rank) * p_values[idx]
    running_max = max(running_max, value)
    adjusted[idx] = min(running_max, 1.0)

print("\n========== GLOBAL HOLM CORRECTION ==========")

for r, adj in zip(results, adjusted):
    status = "SIGNIFICANT" if adj < 0.05 else "NOT SIGNIFICANT"
    print(
        f"{r[0].upper()} | {r[1].upper()} vs {r[2].upper()} | "
        f"Raw p={r[3]:.6f} | Adjusted p={adj:.6f} | {status}"
    )

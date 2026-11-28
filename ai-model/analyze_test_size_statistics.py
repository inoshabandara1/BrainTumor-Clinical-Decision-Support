
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import kruskal, spearmanr

BASE = Path("ai-model/brisc_unet_clean_results/test_analysis")

INPUT = BASE / "test_tumor_size_analysis.csv"

OUTPUT_KW = BASE / "test_size_kruskal_results.csv"
OUTPUT_SP = BASE / "test_size_spearman_results.csv"

df = pd.read_csv(INPUT)

print("\n========== STATISTICAL ANALYSIS ==========")

# 1. Kruskal-Wallis test
kw_results = []

for code, group in df.groupby("class"):

    groups = [
        part["dice"].values
        for _, part in group.groupby("tumor_size_group")
        if len(part) >= 2
    ]

    if len(groups) < 2:
        continue

    statistic, p_value = kruskal(*groups)

    kw_results.append({
        "class": code,
        "groups_compared": len(groups),
        "H_statistic": statistic,
        "p_value": p_value,
        "significant_0.05": p_value < 0.05
    })

kw_df = pd.DataFrame(kw_results)
kw_df.to_csv(OUTPUT_KW, index=False)

print("\n1. KRUSKAL-WALLIS TEST")
print(kw_df.round(6).to_string(index=False))

# 2. Spearman correlation
sp_results = []

for code, group in df.groupby("class"):

    rho, p_value = spearmanr(
        group["tumor_area_percent"],
        group["dice"]
    )

    sp_results.append({
        "class": code,
        "samples": len(group),
        "spearman_rho": rho,
        "p_value": p_value,
        "significant_0.05": p_value < 0.05
    })

sp_df = pd.DataFrame(sp_results)
sp_df.to_csv(OUTPUT_SP, index=False)

print("\n2. SPEARMAN CORRELATION")
print(sp_df.round(6).to_string(index=False))

print("\nSaved Kruskal results:", OUTPUT_KW)
print("Saved Spearman results:", OUTPUT_SP)

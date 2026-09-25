from progression_engine import analyze_progression


print("\n===== PROGRESSION ANALYSIS TESTS =====")


# Test 1: Tumor growth
result_1 = analyze_progression(
    baseline=1000,
    followup=1300
)

print("\n--- Test 1: Tumor Growth ---")
print("Baseline:", result_1["baseline"])
print("Follow-up:", result_1["followup"])
print(
    "Percentage Change:",
    f'{result_1["percentage_change"]:.2f}%'
)
print("Status:", result_1["status"])


# Test 2: Tumor reduction
result_2 = analyze_progression(
    baseline=1000,
    followup=400
)

print("\n--- Test 2: Tumor Reduction ---")
print("Baseline:", result_2["baseline"])
print("Follow-up:", result_2["followup"])
print(
    "Percentage Change:",
    f'{result_2["percentage_change"]:.2f}%'
)
print("Status:", result_2["status"])


# Test 3: Small change
result_3 = analyze_progression(
    baseline=1000,
    followup=1100
)

print("\n--- Test 3: Small Change ---")
print("Baseline:", result_3["baseline"])
print("Follow-up:", result_3["followup"])
print(
    "Percentage Change:",
    f'{result_3["percentage_change"]:.2f}%'
)
print("Status:", result_3["status"])
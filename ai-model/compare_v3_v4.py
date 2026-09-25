import numpy as np
import matplotlib.pyplot as plt


# ==============================
# V3 RESULTS
# ==============================

v3 = {
    "Accuracy": 87.94,
    "Macro Precision": 87.89,
    "Macro Recall": 87.94,
    "Macro F1": 87.67,
    "Meningioma Recall": 72.00
}


# ==============================
# V4 RESULTS
# ==============================

v4 = {
    "Accuracy": 90.50,
    "Macro Precision": 90.32,
    "Macro Recall": 90.50,
    "Macro F1": 90.31,
    "Meningioma Recall": 82.50
}


# ==============================
# PRINT COMPARISON
# ==============================

print("\n===== V3 vs V4 COMPARISON =====")

print(
    f"Accuracy: "
    f"{v3['Accuracy']:.2f}% -> "
    f"{v4['Accuracy']:.2f}% "
    f"(+{v4['Accuracy'] - v3['Accuracy']:.2f})"
)

print(
    f"Macro Precision: "
    f"{v3['Macro Precision']:.2f}% -> "
    f"{v4['Macro Precision']:.2f}% "
    f"(+{v4['Macro Precision'] - v3['Macro Precision']:.2f})"
)

print(
    f"Macro Recall: "
    f"{v3['Macro Recall']:.2f}% -> "
    f"{v4['Macro Recall']:.2f}% "
    f"(+{v4['Macro Recall'] - v3['Macro Recall']:.2f})"
)

print(
    f"Macro F1: "
    f"{v3['Macro F1']:.2f}% -> "
    f"{v4['Macro F1']:.2f}% "
    f"(+{v4['Macro F1'] - v3['Macro F1']:.2f})"
)

print(
    f"Meningioma Recall: "
    f"{v3['Meningioma Recall']:.2f}% -> "
    f"{v4['Meningioma Recall']:.2f}% "
    f"(+{v4['Meningioma Recall'] - v3['Meningioma Recall']:.2f})"
)


# ==============================
# MAIN METRICS GRAPH
# ==============================

metrics = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

v3_values = [
    v3[m] for m in metrics
]

v4_values = [
    v4[m] for m in metrics
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

bars1 = plt.bar(
    x - width / 2,
    v3_values,
    width,
    label="V3"
)

bars2 = plt.bar(
    x + width / 2,
    v4_values,
    width,
    label="V4 - Focal Loss"
)

plt.xticks(
    x,
    metrics,
    rotation=15
)

plt.ylabel("Percentage (%)")

plt.ylim(70, 100)

plt.title(
    "V3 vs V4 Model Performance Comparison"
)

plt.legend()

# Add values above bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.3,
            f"{height:.2f}%",
            ha="center",
            fontsize=9
        )

plt.tight_layout()


graph_path = (
    r"C:\BrainTumorProject\ai-model"
    r"\v3_vs_v4_comparison.png"
)

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nComparison graph saved:")
print(graph_path)


# ==============================
# MENINGIOMA RECALL GRAPH
# ==============================

plt.figure(figsize=(7, 6))

models = ["V3", "V4"]

recall_values = [
    v3["Meningioma Recall"],
    v4["Meningioma Recall"]
]

bars = plt.bar(
    models,
    recall_values
)

plt.ylabel("Recall (%)")

plt.ylim(0, 100)

plt.title(
    "Meningioma Recall: V3 vs V4"
)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()


meningioma_path = (
    r"C:\BrainTumorProject\ai-model"
    r"\meningioma_recall_v3_vs_v4.png"
)

plt.savefig(
    meningioma_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nMeningioma recall graph saved:")
print(meningioma_path)

print("\n===== COMPARISON COMPLETED =====")
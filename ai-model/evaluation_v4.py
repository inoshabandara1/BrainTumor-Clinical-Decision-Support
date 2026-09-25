import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from dataset_loader_v3 import test_ds

MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v4_focal.keras"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# ==============================
# FOCAL LOSS
# ==============================

def focal_loss(gamma=2.0):
    def loss(y_true, y_pred):

        y_true = tf.cast(y_true, tf.int32)

        y_true_one_hot = tf.one_hot(
            y_true,
            depth=len(CLASS_NAMES)
        )

        y_pred = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon()
        )

        cross_entropy = -y_true_one_hot * tf.math.log(y_pred)

        focal_weight = tf.pow(
            1 - y_pred,
            gamma
        )

        loss_value = focal_weight * cross_entropy

        return tf.reduce_sum(
            loss_value,
            axis=-1
        )

    return loss


# ==============================
# LOAD MODEL
# ==============================

print("\n===== LOADING V4 MODEL =====")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("V4 model loaded successfully!")


# ==============================
# GET TRUE LABELS
# ==============================

y_true = []

for images, labels in test_ds:
    y_true.extend(labels.numpy())

y_true = np.array(y_true)


# ==============================
# PREDICTIONS
# ==============================

print("\n===== GENERATING PREDICTIONS =====")

predictions = model.predict(
    test_ds,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)


# ==============================
# CLASSIFICATION REPORT
# ==============================

print("\n===== CLASSIFICATION REPORT =====")

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print(report)


# ==============================
# CONFUSION MATRIX
# ==============================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n===== CONFUSION MATRIX =====")
print(cm)


# ==============================
# SAVE CONFUSION MATRIX
# ==============================

plt.figure(figsize=(8, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title(
    "V4 EfficientNetB0 - Confusion Matrix"
)

plt.tight_layout()

confusion_path = (
    r"C:\BrainTumorProject\ai-model"
    r"\v4_confusion_matrix.png"
)

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix saved:")
print(confusion_path)


# ==============================
# METRIC GRAPH
# ==============================

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    output_dict=True
)

precision = [
    report_dict[c]["precision"]
    for c in CLASS_NAMES
]

recall = [
    report_dict[c]["recall"]
    for c in CLASS_NAMES
]

f1 = [
    report_dict[c]["f1-score"]
    for c in CLASS_NAMES
]


x = np.arange(len(CLASS_NAMES))
width = 0.25

plt.figure(figsize=(10, 6))

plt.bar(
    x - width,
    precision,
    width,
    label="Precision"
)

plt.bar(
    x,
    recall,
    width,
    label="Recall"
)

plt.bar(
    x + width,
    f1,
    width,
    label="F1-score"
)

plt.xticks(
    x,
    CLASS_NAMES
)

plt.ylim(0, 1.05)

plt.ylabel("Score")

plt.xlabel("Brain Tumor Class")

plt.title(
    "V4 EfficientNetB0 - Precision, Recall and F1-score"
)

plt.legend()

plt.tight_layout()

metrics_path = (
    r"C:\BrainTumorProject\ai-model"
    r"\v4_classification_metrics.png"
)

plt.savefig(
    metrics_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nMetrics graph saved:")
print(metrics_path)

print("\n===== V4 EVALUATION COMPLETED =====")
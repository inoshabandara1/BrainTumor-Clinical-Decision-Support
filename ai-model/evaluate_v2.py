import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from dataset_loader_v2 import test_ds


# =========================
# LOAD TRAINED MODEL
# =========================

MODEL_PATH = r"C:\BrainTumorProject\ai-model\brain_tumor_efficientnetb0_finetuned.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print("\n===== MODEL LOADED =====")
print("Model:", MODEL_PATH)


# =========================
# FINAL TEST EVALUATION
# =========================

test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

print("\n===== FINAL TEST RESULT =====")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# =========================
# PREDICTIONS
# =========================

y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)

    predicted_classes = tf.argmax(
        predictions,
        axis=1
    ).numpy()

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


# =========================
# CLASSIFICATION REPORT
# =========================

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
)


# =========================
# CONFUSION MATRIX
# =========================

print("\n===== CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_true,
    y_pred
)

print(cm)
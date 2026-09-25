import tensorflow as tf
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix

from dataset_loader_v3 import test_ds

MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v3_finetuned.keras"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

print("\n===== LOADING V3 FINE-TUNED MODEL =====")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# Collect actual labels and predictions
y_true = []
y_pred = []

print("\n===== GENERATING PREDICTIONS =====")

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

print("\n===== CLASSIFICATION REPORT =====")

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print(report)

print("\n===== CONFUSION MATRIX =====")

cm = confusion_matrix(y_true, y_pred)

print(cm)

print("\n===== CLASS NAMES =====")
print(CLASS_NAMES)
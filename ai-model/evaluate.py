import sys
from pathlib import Path
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

AI_MODEL_DIR = Path(__file__).resolve().parent
sys.path.append(str(AI_MODEL_DIR))

from dataset_loader import test_ds

# Saved trained model
MODEL_PATH = AI_MODEL_DIR / "brain_tumor_efficientnetb0.keras"

print("Loading saved model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Saved model loaded successfully!")

# --------------------------------------------------
# 1. Test Loss and Accuracy
# --------------------------------------------------

print("\n===== TEST EVALUATION =====")

test_loss, test_accuracy = model.evaluate(test_ds)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Accuracy (%): {test_accuracy * 100:.2f}%")

# --------------------------------------------------
# 2. Generate Predictions
# --------------------------------------------------

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)

    predicted_classes = tf.argmax(
        predictions,
        axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes.numpy())

# --------------------------------------------------
# 3. Classification Report
# --------------------------------------------------

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

print("\n===== CLASSIFICATION REPORT =====")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)

print(report)

# --------------------------------------------------
# 4. Confusion Matrix
# --------------------------------------------------

print("===== CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_true,
    y_pred
)

print(cm)

print("\nEvaluation completed successfully!")
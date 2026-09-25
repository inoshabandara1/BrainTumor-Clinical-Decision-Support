import tensorflow as tf
from pathlib import Path
import shutil

from dataset_loader_v2 import test_ds


# =========================
# CONFIGURATION
# =========================

MODEL_PATH = r"C:\BrainTumorProject\ai-model\brain_tumor_efficientnetb0_finetuned.keras"

OUTPUT_DIR = Path(
    r"C:\BrainTumorProject\ai-model\misclassified"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# =========================
# LOAD MODEL
# =========================

model = tf.keras.models.load_model(MODEL_PATH)

print("\n===== MODEL LOADED =====")
print(MODEL_PATH)


# =========================
# FIND MISCLASSIFIED IMAGES
# =========================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for class_name in CLASS_NAMES:
    (OUTPUT_DIR / class_name).mkdir(
        parents=True,
        exist_ok=True
    )


wrong_count = 0
total_count = 0

print("\n===== CHECKING TEST IMAGES =====")

for images, labels in test_ds:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = tf.argmax(
        predictions,
        axis=1
    ).numpy()

    true_classes = labels.numpy()

    for i in range(len(images)):

        total_count += 1

        true_class = int(true_classes[i])
        predicted_class = int(predicted_classes[i])

        if true_class != predicted_class:

            wrong_count += 1

            print(
                f"Wrong: "
                f"{CLASS_NAMES[true_class]} -> "
                f"{CLASS_NAMES[predicted_class]}"
            )


print("\n===== RESULT =====")
print("Total test images:", total_count)
print("Misclassified images:", wrong_count)
print(
    "Correct images:",
    total_count - wrong_count
)

print("\nMisclassified image analysis completed.")
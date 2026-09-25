import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image
import shutil

from sklearn.metrics import confusion_matrix
from dataset_loader_v3 import test_files, test_labels

MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v3_finetuned.keras"
)

OUTPUT_DIR = Path(
    r"C:\BrainTumorProject\ai-model\misclassified_v3"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# Create output folders
for actual_class in CLASS_NAMES:
    for predicted_class in CLASS_NAMES:
        if actual_class != predicted_class:
            folder = OUTPUT_DIR / f"{actual_class}_as_{predicted_class}"
            folder.mkdir(parents=True, exist_ok=True)

print("\n===== LOADING MODEL =====")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

print("\n===== CHECKING TEST IMAGES =====")

wrong_count = 0

for file_path, true_label in zip(test_files, test_labels):

    image = Image.open(file_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array, verbose=0)

    predicted_label = int(np.argmax(prediction[0]))

    true_label = int(true_label)

    if predicted_label != true_label:

        wrong_count += 1

        actual_name = CLASS_NAMES[true_label]
        predicted_name = CLASS_NAMES[predicted_label]

        source = Path(file_path)

        destination_folder = (
            OUTPUT_DIR /
            f"{actual_name}_as_{predicted_name}"
        )

        destination = destination_folder / source.name

        shutil.copy2(source, destination)

print("\n===== MISCLASSIFICATION ANALYSIS =====")

print("Total test images:", len(test_files))
print("Misclassified images:", wrong_count)
print("Correct images:", len(test_files) - wrong_count)

print("\nSaved misclassified images to:")
print(OUTPUT_DIR)

print("\n===== MISCLASSIFICATION SUMMARY =====")

for actual_class in CLASS_NAMES:

    for predicted_class in CLASS_NAMES:

        if actual_class == predicted_class:
            continue

        folder = OUTPUT_DIR / f"{actual_class}_as_{predicted_class}"

        count = len(list(folder.glob("*")))

        if count > 0:
            print(
                f"{actual_class} → {predicted_class}: "
                f"{count}"
            )
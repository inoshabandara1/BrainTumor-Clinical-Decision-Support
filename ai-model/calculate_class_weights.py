from pathlib import Path
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


# =========================
# DATASET PATH
# =========================

TRAIN_DIR = Path(
    r"C:\BrainTumorProject\dataset\Brain Tumor MRI Dataset\Training"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# =========================
# COUNT TRAINING IMAGES
# =========================

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

labels = []

for class_index, class_name in enumerate(CLASS_NAMES):

    class_folder = TRAIN_DIR / class_name

    image_count = sum(
        1
        for file in class_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in extensions
    )

    labels.extend([class_index] * image_count)

    print(f"{class_name}: {image_count}")


# =========================
# CALCULATE CLASS WEIGHTS
# =========================

labels = np.array(labels)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=labels
)


# =========================
# DISPLAY RESULTS
# =========================

print("\n===== CLASS WEIGHTS =====")

for class_index, weight in enumerate(class_weights):
    print(
        f"{CLASS_NAMES[class_index]}: "
        f"{weight:.4f}"
    )

print("\nClass weights calculated successfully.")
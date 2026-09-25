from pathlib import Path

DATASET_DIR = Path(r"C:\BrainTumorProject\dataset\Brain Tumor MRI Dataset")

TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = DATASET_DIR / "Testing"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


def count_images(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    return sum(
        1 for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    )


print("\n===== DATASET CLASS DISTRIBUTION =====")

print("\n--- TRAINING DATA ---")

total_train = 0

for class_name in CLASSES:
    folder = TRAIN_DIR / class_name
    count = count_images(folder)
    total_train += count
    print(f"{class_name}: {count}")

print(f"Total Training Images: {total_train}")


print("\n--- TESTING DATA ---")

total_test = 0

for class_name in CLASSES:
    folder = TEST_DIR / class_name
    count = count_images(folder)
    total_test += count
    print(f"{class_name}: {count}")

print(f"Total Testing Images: {total_test}")


print("\n===== SUMMARY =====")
print("Training:", total_train)
print("Testing :", total_test)
print("Total   :", total_train + total_test)
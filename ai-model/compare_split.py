import tensorflow as tf

from dataset_loader_v2 import train_ds, val_ds, test_ds


CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


def count_labels(dataset):
    counts = [0] * len(CLASS_NAMES)

    for _, labels in dataset:
        for label in labels.numpy():
            counts[int(label)] += 1

    return counts


print("\n===== DATASET SPLIT COMPARISON =====")

train_counts = count_labels(train_ds)
val_counts = count_labels(val_ds)
test_counts = count_labels(test_ds)


print("\n--- TRAINING ---")
for name, count in zip(CLASS_NAMES, train_counts):
    print(f"{name}: {count}")

print("\n--- VALIDATION ---")
for name, count in zip(CLASS_NAMES, val_counts):
    print(f"{name}: {count}")

print("\n--- TESTING ---")
for name, count in zip(CLASS_NAMES, test_counts):
    print(f"{name}: {count}")


print("\n===== SUMMARY =====")

print("Training total:", sum(train_counts))
print("Validation total:", sum(val_counts))
print("Testing total:", sum(test_counts))
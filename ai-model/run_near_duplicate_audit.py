import pandas as pd
import numpy as np
from PIL import Image
from scipy.fft import dctn
from pathlib import Path
from itertools import combinations

TRAIN_CSV = "ai-model/brisc_splits_clean/train.csv"
VAL_CSV = "ai-model/brisc_splits_clean/validation.csv"

OUTPUT_DIR = Path("ai-model/brisc_unet_clean_results/class_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Calculate 64-bit perceptual hash
def calculate_phash(image_path):
    with Image.open(image_path) as img:
        img = img.convert("L").resize((32, 32))
        pixels = np.asarray(img, dtype=np.float32)

    dct = dctn(pixels, type=2, norm="ortho")
    low_freq = dct[:8, :8].flatten()

    median = np.median(low_freq[1:])
    bits = low_freq > median

    return bits


def hamming_distance(hash1, hash2):
    return int(np.count_nonzero(hash1 != hash2))


print("Loading split files...")

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

print("\nCalculating training hashes...")

train_hashes = []

for i, row in train_df.iterrows():
    h = calculate_phash(row["image"])
    train_hashes.append((row["image"], row["class"], h))

    if (i + 1) % 500 == 0:
        print(f"Training processed: {i + 1}/{len(train_df)}")

print("\nCalculating validation hashes...")

val_hashes = []

for i, row in val_df.iterrows():
    h = calculate_phash(row["image"])
    val_hashes.append((row["image"], row["class"], h))

    if (i + 1) % 200 == 0:
        print(f"Validation processed: {i + 1}/{len(val_df)}")

print("\nComparing training and validation images...")

results = []

for i, (train_path, train_class, train_hash) in enumerate(train_hashes):

    for val_path, val_class, val_hash in val_hashes:

        distance = hamming_distance(train_hash, val_hash)

        if distance <= 10:
            results.append({
                "train_image": train_path,
                "validation_image": val_path,
                "train_class": train_class,
                "validation_class": val_class,
                "hamming_distance": distance,
                "similarity_percent": (64 - distance) / 64 * 100
            })

    if (i + 1) % 100 == 0:
        print(f"Compared training images: {i + 1}/{len(train_hashes)}")

results_df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "near_duplicate_audit.csv"
results_df.to_csv(output_path, index=False)

print("\n========== NEAR-DUPLICATE AUDIT ==========")
print("Pairs with distance <= 10:", len(results_df))

if not results_df.empty:
    print("\nDistance distribution:")
    print(results_df["hamming_distance"].value_counts().sort_index())

    print("\nSame-class pairs:",
          (results_df["train_class"] == results_df["validation_class"]).sum())

    print("\nTop 20 closest pairs:")
    print(
        results_df.sort_values("hamming_distance")
        .head(20)
        .to_string(index=False)
    )
else:
    print("No candidate pairs found at threshold <= 10.")

print("\nSaved:", output_path)

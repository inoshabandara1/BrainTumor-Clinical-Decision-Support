
import pandas as pd

PATH = "brisc-dataset/brisc2025/manifest.csv"

df = pd.read_csv(PATH)

print("MANIFEST COLUMNS:")
print(df.columns.tolist())

# Keep segmentation MRI image records, excluding masks
images = df[
    (df["task"].astype(str).str.lower() == "segmentation") &
    (~df["is_mask"].astype(bool))
].copy()

print("\nSegmentation image records:", len(images))
print("\nAvailable metadata fields:")
for col in ["index", "split", "tumor_code", "plane_code", "sequence"]:
    if col in images.columns:
        print(f"{col}: {images[col].nunique()} unique values")

# Find indexes appearing in both original train and test
train_ids = set(images.loc[images["split"] == "train", "index"])
test_ids = set(images.loc[images["split"] == "test", "index"])

overlap = sorted(train_ids.intersection(test_ids))

print("\nOriginal train unique indexes:", len(train_ids))
print("Original test unique indexes:", len(test_ids))
print("Indexes appearing in both:", len(overlap))

if overlap:
    print("\nFirst 20 overlapping indexes:")
    print(overlap[:20])

    print("\nExample records for first overlapping index:")
    example = images[images["index"] == overlap[0]]
    print(example[
        ["filename", "split", "index", "tumor_code", "plane_code"]
    ].to_string(index=False))

# Check whether patient identifiers exist
possible_patient_fields = [
    c for c in df.columns
    if any(word in c.lower() for word in
           ["patient", "subject", "study", "series", "acquisition"])
]

print("\nPossible patient/study identifier fields:")
print(possible_patient_fields if possible_patient_fields else "None found")

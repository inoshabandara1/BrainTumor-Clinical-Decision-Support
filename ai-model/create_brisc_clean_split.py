from pathlib import Path
import hashlib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Combine the existing training and validation records
train = pd.read_csv("ai-model/brisc_splits/train.csv")
val = pd.read_csv("ai-model/brisc_splits/validation.csv")

df = pd.concat([train, val], ignore_index=True)
df = df.drop_duplicates(subset=["image"]).reset_index(drop=True)

# Calculate exact image-content hashes
def get_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

print("Calculating image hashes...")

df["image_hash"] = df["image"].apply(get_hash)

# Group identical images so they cannot cross splits
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

best_split = None
best_score = float("inf")

# Choose the fold with class proportions closest to the full dataset
for train_idx, val_idx in splitter.split(
    df, df["class"], groups=df["image_hash"]
):
    candidate = df.iloc[val_idx]
    proportions = candidate["class"].value_counts(normalize=True)
    overall = df["class"].value_counts(normalize=True)

    score = sum(
        abs(proportions.get(c, 0) - overall.get(c, 0))
        for c in overall.index
    )

    if score < best_score:
        best_score = score
        best_split = (train_idx, val_idx)

train_idx, val_idx = best_split

clean_train = df.iloc[train_idx].drop(columns=["image_hash"])
clean_val = df.iloc[val_idx].drop(columns=["image_hash"])

# Save into a separate directory; preserve existing CSV files
output_dir = Path("ai-model/brisc_splits_clean")
output_dir.mkdir(exist_ok=True)

clean_train.to_csv(output_dir / "train.csv", index=False)
clean_val.to_csv(output_dir / "validation.csv", index=False)

# Verify no identical image hashes cross the split
train_hashes = set(df.iloc[train_idx]["image_hash"])
val_hashes = set(df.iloc[val_idx]["image_hash"])
overlap = train_hashes.intersection(val_hashes)

print("\n========== CLEAN SPLIT RESULTS ==========")
print("Total samples:", len(df))
print("Training samples:", len(clean_train))
print("Validation samples:", len(clean_val))
print("Training class distribution:")
print(clean_train["class"].value_counts())
print("\nValidation class distribution:")
print(clean_val["class"].value_counts())
print("\nDuplicate hash overlap:", len(overlap))
print("Validation percentage:", round(len(clean_val) / len(df) * 100, 2))

if overlap:
    print("ERROR: Duplicate groups crossed splits!")
else:
    print("PASS: No exact duplicate images cross the splits.")

print("\nSaved to:", output_dir)

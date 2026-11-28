
from pathlib import Path
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from unet_slice_dataset import BraTSSliceDataset
from unet_model import UNet


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_DIR
    / "segmentation-dataset"
    / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

# Save as a NEW checkpoint.
# The original best_unet_brats.pth will not be overwritten.
MODEL_SAVE_PATH = (
    PROJECT_DIR
    / "ai-model"
    / "progression"
    / "best_unet_brats_20epoch_5percent.pth"
)

# Dataset configuration
DATASET_FRACTION = 0.05
TRAIN_RATIO = 0.80

# Training parameters
BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 1e-4

# RAM-safe cache
CACHE_SIZE = 3

# Reproducibility
RANDOM_SEED = 42


# ============================================================
# VALIDATE PATHS
# ============================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_PATH}"
    )

if MODEL_SAVE_PATH.exists():
    raise FileExistsError(
        "The new experiment checkpoint already exists. "
        "Choose a different filename before training."
    )


# ============================================================
# RANDOM SEED
# ============================================================

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("U-NET TRAINING - 20 EPOCHS / 5% DATASET")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("=" * 60)


# ============================================================
# FIND CASES
# ============================================================

all_cases = sorted([
    p for p in DATASET_PATH.iterdir()
    if p.is_dir()
])

print("Total BraTS cases:", len(all_cases))

if len(all_cases) == 0:
    raise RuntimeError("No dataset cases found.")


# ============================================================
# SELECT 5% CASES
# ============================================================

random.shuffle(all_cases)

num_selected = max(
    1,
    int(len(all_cases) * DATASET_FRACTION)
)

selected_cases = all_cases[:num_selected]

print("Dataset fraction:", DATASET_FRACTION)
print("Selected cases:", len(selected_cases))


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

random.shuffle(selected_cases)

num_train = int(
    len(selected_cases) * TRAIN_RATIO
)

train_cases = selected_cases[:num_train]
val_cases = selected_cases[num_train:]

print("Training cases:", len(train_cases))
print("Validation cases:", len(val_cases))

if len(train_cases) == 0 or len(val_cases) == 0:
    raise RuntimeError(
        "Training or validation split is empty."
    )

print("=" * 60)


# ============================================================
# CREATE TRAINING DATASET
# ============================================================

print("\nCreating training dataset...")

train_dataset = BraTSSliceDataset(
    DATASET_PATH,
    tumor_only=True,
    selected_cases=train_cases,
    cache_size=CACHE_SIZE
)

print("Training slices:", len(train_dataset))

if len(train_dataset) == 0:
    raise RuntimeError("No training slices found.")


# ============================================================
# CREATE VALIDATION DATASET
# ============================================================

print("\nCreating validation dataset...")

val_dataset = BraTSSliceDataset(
    DATASET_PATH,
    tumor_only=True,
    selected_cases=val_cases,
    cache_size=CACHE_SIZE
)

print("Validation slices:", len(val_dataset))

if len(val_dataset) == 0:
    raise RuntimeError("No validation slices found.")

print("=" * 60)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("\nTraining batches:", len(train_loader))
print("Validation batches:", len(val_loader))

print("=" * 60)


# ============================================================
# CREATE U-NET
# ============================================================

model = UNet(
    in_channels=1,
    out_channels=1
)

model = model.to(device)

print("\nU-Net model created.")

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_parameters)

print("=" * 60)


# ============================================================
# LOSS FUNCTIONS
# ============================================================

bce_loss = nn.BCEWithLogitsLoss()


def dice_loss(predictions, targets, smooth=1.0):

    predictions = torch.sigmoid(predictions)

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    intersection = (
        predictions * targets
    ).sum()

    dice = (
        2.0 * intersection + smooth
    ) / (
        predictions.sum() + targets.sum() + smooth
    )

    return 1.0 - dice


def combined_loss(predictions, targets):

    return (
        dice_loss(predictions, targets)
        +
        bce_loss(predictions, targets)
    )


# ============================================================
# DICE SCORE
# ============================================================

def dice_score(
    predictions,
    targets,
    threshold=0.5,
    smooth=1.0
):

    predictions = torch.sigmoid(predictions)

    predictions = (
        predictions > threshold
    ).float()

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    intersection = (
        predictions * targets
    ).sum()

    dice = (
        2.0 * intersection + smooth
    ) / (
        predictions.sum() + targets.sum() + smooth
    )

    return dice.item()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

best_val_loss = float("inf")
training_start_time = time.time()

for epoch in range(EPOCHS):

    epoch_start_time = time.time()

    # --------------------------------------------------------
    # TRAINING MODE
    # --------------------------------------------------------

    model.train()

    train_loss = 0.0
    train_dice = 0.0

    for batch_index, batch in enumerate(train_loader):

        images, masks, _, _ = batch

        images = images.to(
            device,
            non_blocking=True
        )

        masks = masks.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad()

        predictions = model(images)

        loss = combined_loss(
            predictions,
            masks
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        train_dice += dice_score(
            predictions.detach(),
            masks
        )

    train_loss /= len(train_loader)
    train_dice /= len(train_loader)


    # --------------------------------------------------------
    # VALIDATION MODE
    # --------------------------------------------------------

    model.eval()

    val_loss = 0.0
    val_dice = 0.0

    with torch.no_grad():

        for batch in val_loader:

            images, masks, _, _ = batch

            images = images.to(
                device,
                non_blocking=True
            )

            masks = masks.to(
                device,
                non_blocking=True
            )

            predictions = model(images)

            loss = combined_loss(
                predictions,
                masks
            )

            val_loss += loss.item()

            val_dice += dice_score(
                predictions,
                masks
            )

    val_loss /= len(val_loader)
    val_dice /= len(val_loader)


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    epoch_time = time.time() - epoch_start_time

    print()
    print("=" * 60)

    print(f"Epoch {epoch + 1}/{EPOCHS}")

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Dice: {train_dice:.4f}")

    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Dice: {val_dice:.4f}")

    print(f"Epoch Time: {epoch_time / 60:.2f} minutes")

    print("=" * 60)


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_dice": val_dice,
                "epoch": epoch + 1
            },
            MODEL_SAVE_PATH
        )

        print("Best model saved!")
        print("Checkpoint:", MODEL_SAVE_PATH)


# ============================================================
# TRAINING COMPLETE
# ============================================================

total_training_time = (
    time.time() - training_start_time
)

print()
print("=" * 60)

print("TRAINING COMPLETED")

print("Total epochs:", EPOCHS)
print("Dataset fraction:", DATASET_FRACTION)
print("Training cases:", len(train_cases))
print("Validation cases:", len(val_cases))

print("Best validation loss:", best_val_loss)

print("Total training time:",
      f"{total_training_time / 60:.2f} minutes")

print("New model saved at:")
print(MODEL_SAVE_PATH)

print("=" * 60)

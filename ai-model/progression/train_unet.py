from pathlib import Path
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from unet_slice_dataset import BraTSSliceDataset
from unet_model import UNet


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = (
    "/mnt/c/BrainTumorProject/"
    "segmentation-dataset/"
    "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

MODEL_SAVE_PATH = (
    "/mnt/c/BrainTumorProject/"
    "ai-model/progression/"
    "best_unet_brats.pth"
)

# Use 10% of BraTS dataset
DATASET_FRACTION = 0.008

# Train / validation split
TRAIN_RATIO = 0.80

# Training parameters
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 1e-4

# RAM-safe cache
CACHE_SIZE = 3

# Reproducibility
RANDOM_SEED = 42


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
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)

print(
    "Device:",
    device
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("=" * 60)


# ============================================================
# FIND CASES
# ============================================================

all_cases = sorted([
    p
    for p in Path(DATASET_PATH).iterdir()
    if p.is_dir()
])

print(
    "Total BraTS cases:",
    len(all_cases)
)


# ============================================================
# SELECT 10% CASES
# ============================================================

random.shuffle(
    all_cases
)

num_selected = max(
    1,
    int(
        len(all_cases)
        * DATASET_FRACTION
    )
)

selected_cases = all_cases[
    :num_selected
]

print(
    "Selected cases:",
    len(selected_cases)
)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

random.shuffle(
    selected_cases
)

num_train = int(
    len(selected_cases)
    * TRAIN_RATIO
)

train_cases = selected_cases[
    :num_train
]

val_cases = selected_cases[
    num_train:
]

print(
    "Training cases:",
    len(train_cases)
)

print(
    "Validation cases:",
    len(val_cases)
)

print("=" * 60)


# ============================================================
# CREATE TRAINING DATASET
# ============================================================

print()
print(
    "Creating training dataset..."
)

train_dataset = BraTSSliceDataset(
    DATASET_PATH,
    tumor_only=True,
    selected_cases=train_cases,
    cache_size=CACHE_SIZE
)

print()

print(
    "Training slices:",
    len(train_dataset)
)


# ============================================================
# CREATE VALIDATION DATASET
# ============================================================

print()
print(
    "Creating validation dataset..."
)

val_dataset = BraTSSliceDataset(
    DATASET_PATH,
    tumor_only=True,
    selected_cases=val_cases,
    cache_size=CACHE_SIZE
)

print()

print(
    "Validation slices:",
    len(val_dataset)
)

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


print()
print(
    "Training batches:",
    len(train_loader)
)

print(
    "Validation batches:",
    len(val_loader)
)

print("=" * 60)


# ============================================================
# CREATE U-NET
# ============================================================

model = UNet(
    in_channels=1,
    out_channels=1
)

model = model.to(device)

print()
print(
    "U-Net model created."
)

print(
    "Total parameters:",
    sum(
        p.numel()
        for p in model.parameters()
    )
)

print("=" * 60)


# ============================================================
# LOSS FUNCTIONS
# ============================================================

bce_loss = nn.BCEWithLogitsLoss()


def dice_loss(
    predictions,
    targets,
    smooth=1.0
):

    predictions = torch.sigmoid(
        predictions
    )

    predictions = predictions.view(
        -1
    )

    targets = targets.view(
        -1
    )

    intersection = (
        predictions
        * targets
    ).sum()

    dice = (
        2.0 * intersection
        + smooth
    ) / (
        predictions.sum()
        + targets.sum()
        + smooth
    )

    return 1.0 - dice


def combined_loss(
    predictions,
    targets
):

    return (
        dice_loss(
            predictions,
            targets
        )
        +
        bce_loss(
            predictions,
            targets
        )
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

    predictions = torch.sigmoid(
        predictions
    )

    predictions = (
        predictions > threshold
    ).float()

    predictions = predictions.view(
        -1
    )

    targets = targets.view(
        -1
    )

    intersection = (
        predictions
        * targets
    ).sum()

    dice = (
        2.0 * intersection
        + smooth
    ) / (
        predictions.sum()
        + targets.sum()
        + smooth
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


for epoch in range(EPOCHS):

    # --------------------------------------------------------
    # TRAINING MODE
    # --------------------------------------------------------

    model.train()

    train_loss = 0.0

    train_dice = 0.0

    for batch_index, batch in enumerate(
        train_loader
    ):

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

        predictions = model(
            images
        )

        loss = combined_loss(
            predictions,
            masks
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        train_dice += dice_score(
            predictions,
            masks
        )

    train_loss /= len(
        train_loader
    )

    train_dice /= len(
        train_loader
    )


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

            predictions = model(
                images
            )

            loss = combined_loss(
                predictions,
                masks
            )

            val_loss += loss.item()

            val_dice += dice_score(
                predictions,
                masks
            )

    val_loss /= len(
        val_loader
    )

    val_dice /= len(
        val_loader
    )


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print()
    print("=" * 60)

    print(
        f"Epoch "
        f"{epoch + 1}/{EPOCHS}"
    )

    print(
        f"Train Loss: "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Dice: "
        f"{train_dice:.4f}"
    )

    print(
        f"Val Loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Val Dice: "
        f"{val_dice:.4f}"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "val_loss":
                    val_loss,

                "val_dice":
                    val_dice,

                "epoch":
                    epoch + 1
            },
            MODEL_SAVE_PATH
        )

        print(
            "Best model saved!"
        )


# ============================================================
# TRAINING COMPLETE
# ============================================================

print()
print("=" * 60)

print(
    "Training completed."
)

print(
    "Best model saved at:"
)

print(
    MODEL_SAVE_PATH
)

print("=" * 60)
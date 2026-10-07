from pathlib import Path
import random

import torch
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

MODEL_PATH = (
    "/mnt/c/BrainTumorProject/"
    "ai-model/progression/"
    "best_unet_brats.pth"
)

DATASET_FRACTION = 0.008
TRAIN_RATIO = 0.80

BATCH_SIZE = 4
CACHE_SIZE = 3

RANDOM_SEED = 42


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("U-NET MODEL EVALUATION")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("=" * 60)


# ============================================================
# RECREATE SAME TRAIN / VALIDATION SPLIT
# ============================================================

random.seed(RANDOM_SEED)

all_cases = sorted([
    p
    for p in Path(DATASET_PATH).iterdir()
    if p.is_dir()
])

random.shuffle(all_cases)

num_selected = max(
    1,
    int(
        len(all_cases)
        * DATASET_FRACTION
    )
)

selected_cases = all_cases[:num_selected]

random.shuffle(selected_cases)

num_train = int(
    len(selected_cases)
    * TRAIN_RATIO
)

train_cases = selected_cases[:num_train]

val_cases = selected_cases[num_train:]


print("Total cases:", len(all_cases))
print("Selected cases:", len(selected_cases))
print("Training cases:", len(train_cases))
print("Validation cases:", len(val_cases))

print("=" * 60)


# ============================================================
# VALIDATION DATASET
# ============================================================

val_dataset = BraTSSliceDataset(
    DATASET_PATH,
    tumor_only=True,
    selected_cases=val_cases,
    cache_size=CACHE_SIZE
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Validation slices:", len(val_dataset))

print("=" * 60)


# ============================================================
# CREATE MODEL
# ============================================================

model = UNet(
    in_channels=1,
    out_channels=1
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

model.eval()

print("U-Net model loaded successfully.")

if "epoch" in checkpoint:
    print(
        "Best model epoch:",
        checkpoint["epoch"]
    )

if "val_dice" in checkpoint:
    print(
        "Saved validation Dice:",
        f"{checkpoint['val_dice']:.4f}"
    )

print("=" * 60)


# ============================================================
# EVALUATION FUNCTIONS
# ============================================================

def calculate_dice(
    prediction,
    target
):

    prediction = prediction.float()
    target = target.float()

    intersection = (
        prediction * target
    ).sum()

    dice = (
        2.0 * intersection + 1.0
    ) / (
        prediction.sum()
        + target.sum()
        + 1.0
    )

    return dice.item()


def calculate_iou(
    prediction,
    target
):

    prediction = prediction.float()
    target = target.float()

    intersection = (
        prediction * target
    ).sum()

    union = (
        prediction
        + target
        - prediction * target
    ).sum()

    iou = (
        intersection + 1.0
    ) / (
        union + 1.0
    )

    return iou.item()


# ============================================================
# MODEL EVALUATION
# ============================================================

all_dice_scores = []
all_iou_scores = []

total_slices = 0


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

        probabilities = torch.sigmoid(
            predictions
        )

        predicted_masks = (
            probabilities > 0.5
        ).float()

        for i in range(
            images.size(0)
        ):

            dice = calculate_dice(
                predicted_masks[i],
                masks[i]
            )

            iou = calculate_iou(
                predicted_masks[i],
                masks[i]
            )

            all_dice_scores.append(
                dice
            )

            all_iou_scores.append(
                iou
            )

            total_slices += 1


# ============================================================
# FINAL RESULTS
# ============================================================

mean_dice = (
    sum(all_dice_scores)
    / len(all_dice_scores)
)

mean_iou = (
    sum(all_iou_scores)
    / len(all_iou_scores)
)

dice_std = (
    torch.tensor(
        all_dice_scores
    ).std().item()
)


print()
print("=" * 60)
print("FINAL U-NET EVALUATION RESULTS")
print("=" * 60)

print(
    "Evaluated slices:",
    total_slices
)

print(
    f"Mean Dice: "
    f"{mean_dice:.4f}"
)

print(
    f"Mean IoU: "
    f"{mean_iou:.4f}"
)

print(
    f"Dice Std: "
    f"{dice_std:.4f}"
)

print("=" * 60)


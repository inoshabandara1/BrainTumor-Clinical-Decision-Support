
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET = (
    PROJECT_DIR
    / "segmentation-dataset"
    / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

CHECKPOINT_PATH = (
    PROJECT_DIR
    / "ai-model"
    / "progression"
    / "best_unet_brats_20epoch_5percent.pth"
)

PATIENTS = [
    "BraTS-GLI-00008-000",
    "BraTS-GLI-00008-001",
]

THRESHOLD = 0.5


# ------------------------------------------------------------
# IMPORT U-NET ARCHITECTURE
# ------------------------------------------------------------

sys.path.insert(
    0,
    str(PROJECT_DIR / "ai-model" / "progression")
)

from unet_model import UNet


# ------------------------------------------------------------
# DEVICE
# ------------------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------------------
# LOAD NEW CHECKPOINT
# ------------------------------------------------------------

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

model = UNet(
    in_channels=1,
    out_channels=1
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("=" * 60)
print("NEW U-NET MODEL EVALUATION")
print("=" * 60)

print("Device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Checkpoint:", CHECKPOINT_PATH.name)
print("Saved epoch:", checkpoint["epoch"])
print("Validation Dice:", checkpoint["val_dice"])
print("Validation Loss:", checkpoint["val_loss"])
print("Threshold:", THRESHOLD)

print("=" * 60)


# ------------------------------------------------------------
# EVALUATE ONE PATIENT
# ------------------------------------------------------------

def evaluate_patient(patient):

    image_path = (
        DATASET / patient / f"{patient}-t2f.nii.gz"
    )

    mask_path = (
        DATASET / patient / f"{patient}-seg.nii.gz"
    )

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    image_nii = nib.load(str(image_path))
    mask_nii = nib.load(str(mask_path))

    image = image_nii.get_fdata().astype(np.float32)
    ground_truth = mask_nii.get_fdata() > 0

    # Check image and mask alignment
    if image.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: {patient}"
        )

    if not np.allclose(
        image_nii.affine,
        mask_nii.affine
    ):
        raise ValueError(
            f"Affine mismatch: {patient}"
        )

    # Z-score normalization
    image = (
        image - image.mean()
    ) / (
        image.std() + 1e-8
    )

    predicted_mask = np.zeros(
        image.shape,
        dtype=bool
    )

    # Slice-wise U-Net prediction
    with torch.no_grad():

        for z in range(image.shape[2]):

            image_slice = image[:, :, z]

            tensor = torch.from_numpy(
                image_slice.copy()
            ).unsqueeze(0).unsqueeze(0)

            tensor = F.interpolate(
                tensor,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            ).to(device)

            prediction = torch.sigmoid(
                model(tensor)
            )

            prediction = (
                prediction > THRESHOLD
            ).float()

            prediction = F.interpolate(
                prediction.cpu(),
                size=image.shape[:2],
                mode="nearest"
            )

            predicted_mask[:, :, z] = (
                prediction.squeeze().numpy() > 0
            )

    # Whole Tumor ground truth: labels 1, 2, 3
    intersection = np.logical_and(
        predicted_mask,
        ground_truth
    ).sum()

    predicted_voxels = int(
        predicted_mask.sum()
    )

    ground_truth_voxels = int(
        ground_truth.sum()
    )

    union = np.logical_or(
        predicted_mask,
        ground_truth
    ).sum()

    dice = (
        2.0 * intersection
        / (predicted_voxels + ground_truth_voxels)
        if predicted_voxels + ground_truth_voxels > 0
        else 1.0
    )

    iou = (
        intersection / union
        if union > 0
        else 1.0
    )

    print("\n" + "=" * 60)
    print("PATIENT:", patient)
    print("=" * 60)

    print("Predicted voxels :", predicted_voxels)
    print("Ground truth     :", ground_truth_voxels)
    print("Intersection     :", int(intersection))

    print(
        f"Dice Score       : {dice:.4f} "
        f"({dice * 100:.2f}%)"
    )

    print(
        f"IoU              : {iou:.4f} "
        f"({iou * 100:.2f}%)"
    )

    return dice, iou


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

if __name__ == "__main__":

    results = {}

    for patient in PATIENTS:
        results[patient] = evaluate_patient(patient)

    print("\n" + "=" * 60)
    print("NEW MODEL EVALUATION SUMMARY")
    print("=" * 60)

    for patient, (dice, iou) in results.items():
        print(
            f"{patient}: Dice={dice:.4f}, IoU={iou:.4f}"
        )

    print("\nEvaluation completed successfully.")

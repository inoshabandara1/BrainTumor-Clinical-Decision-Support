
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_DIR
    / "segmentation-dataset"
    / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

PROGRESSION_DIR = (
    PROJECT_DIR / "ai-model" / "progression"
)

OLD_CHECKPOINT = (
    PROGRESSION_DIR / "best_unet_brats.pth"
)

NEW_CHECKPOINT = (
    PROGRESSION_DIR / "best_unet_brats_20epoch_5percent.pth"
)

PATIENTS = [
    "BraTS-GLI-00008-000",
    "BraTS-GLI-00008-001",
]

THRESHOLD = 0.5


# ============================================================
# IMPORT U-NET
# ============================================================

sys.path.insert(0, str(PROGRESSION_DIR))

from unet_model import UNet


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD MODELS
# ============================================================

def load_model(checkpoint_path):

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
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

    return model, checkpoint


old_model, old_info = load_model(OLD_CHECKPOINT)
new_model, new_info = load_model(NEW_CHECKPOINT)


# ============================================================
# PREDICT 3D MASK AND CALCULATE VOLUME
# ============================================================

def predict_volume(model, image_path):

    image_nii = nib.load(str(image_path))

    image = image_nii.get_fdata().astype(np.float32)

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

    voxel_count = int(predicted_mask.sum())

    # NIfTI voxel spacing
    spacing = image_nii.header.get_zooms()[:3]

    voxel_volume_mm3 = float(
        np.prod(spacing)
    )

    volume_mm3 = (
        voxel_count * voxel_volume_mm3
    )

    volume_ml = volume_mm3 / 1000.0

    return {
        "voxel_count": voxel_count,
        "spacing": spacing,
        "volume_mm3": volume_mm3,
        "volume_ml": volume_ml
    }


# ============================================================
# GROUND TRUTH VOLUME
# ============================================================

def ground_truth_volume(mask_path):

    mask_nii = nib.load(str(mask_path))

    mask = mask_nii.get_fdata() > 0

    voxel_count = int(mask.sum())

    spacing = mask_nii.header.get_zooms()[:3]

    voxel_volume_mm3 = float(
        np.prod(spacing)
    )

    volume_mm3 = voxel_count * voxel_volume_mm3

    return {
        "voxel_count": voxel_count,
        "volume_mm3": volume_mm3,
        "volume_ml": volume_mm3 / 1000.0
    }


# ============================================================
# MAIN COMPARISON
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("OLD U-NET VS NEW U-NET VOLUME COMPARISON")
    print("=" * 65)

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nOLD MODEL")
    print("Saved epoch:", old_info["epoch"])
    print("Validation Dice:", old_info["val_dice"])

    print("\nNEW MODEL")
    print("Saved epoch:", new_info["epoch"])
    print("Validation Dice:", new_info["val_dice"])

    for patient in PATIENTS:

        image_path = (
            DATASET_PATH
            / patient
            / f"{patient}-t2f.nii.gz"
        )

        mask_path = (
            DATASET_PATH
            / patient
            / f"{patient}-seg.nii.gz"
        )

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        old_result = predict_volume(
            old_model,
            image_path
        )

        new_result = predict_volume(
            new_model,
            image_path
        )

        gt_result = ground_truth_volume(
            mask_path
        )

        old_volume = old_result["volume_ml"]
        new_volume = new_result["volume_ml"]
        gt_volume = gt_result["volume_ml"]

        volume_change = (
            new_volume - old_volume
        )

        percentage_change = (
            volume_change / old_volume * 100
            if old_volume > 0
            else 0.0
        )

        print("\n" + "=" * 65)
        print("PATIENT:", patient)
        print("=" * 65)

        print("\nGROUND TRUTH")
        print("GT voxels:", gt_result["voxel_count"])
        print(f"GT volume: {gt_volume:.2f} mL")

        print("\nOLD MODEL")
        print("Predicted voxels:", old_result["voxel_count"])
        print(f"Predicted volume: {old_volume:.2f} mL")

        print("\nNEW MODEL")
        print("Predicted voxels:", new_result["voxel_count"])
        print(f"Predicted volume: {new_volume:.2f} mL")

        print("\nMODEL VOLUME DIFFERENCE")
        print(f"Volume difference: {volume_change:+.2f} mL")
        print(f"Percentage change: {percentage_change:+.2f}%")

    print("\n" + "=" * 65)
    print("VOLUME COMPARISON COMPLETED")
    print("=" * 65)

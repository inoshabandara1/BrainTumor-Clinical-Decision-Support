
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

# Import the existing trained U-Net predictor
sys.path.insert(0, str(Path("ai-model").resolve()))
from progression import tumor_volume_predictor as tv


DATASET = Path(
    "segmentation-dataset/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

PATIENTS = [
    "BraTS-GLI-00008-000",
    "BraTS-GLI-00008-001",
]


def evaluate_patient(patient):

    image_path = DATASET / patient / f"{patient}-t2f.nii.gz"
    mask_path = DATASET / patient / f"{patient}-seg.nii.gz"

    image_nii = nib.load(str(image_path))
    mask_nii = nib.load(str(mask_path))

    image = image_nii.get_fdata().astype(np.float32)
    ground_truth = mask_nii.get_fdata() > 0

    # Check image and ground-truth alignment
    if image.shape != ground_truth.shape:
        raise ValueError(f"Shape mismatch: {patient}")

    if not np.allclose(image_nii.affine, mask_nii.affine):
        raise ValueError(f"Affine mismatch: {patient}")

    # Same normalization as the existing predictor
    image = (image - image.mean()) / (image.std() + 1e-8)

    predicted_mask = np.zeros(image.shape, dtype=bool)

    # Same slice-wise inference as tumor_volume_predictor.py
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
            ).to(tv.device)

            prediction = torch.sigmoid(tv.model(tensor))
            prediction = (prediction > 0.5).float()

            prediction = F.interpolate(
                prediction.cpu(),
                size=image.shape[:2],
                mode="nearest"
            )

            predicted_mask[:, :, z] = (
                prediction.squeeze().numpy() > 0
            )

    # Whole Tumor ground truth: labels 1, 2 and 3
    intersection = np.logical_and(
        predicted_mask, ground_truth
    ).sum()

    predicted_voxels = int(predicted_mask.sum())
    ground_truth_voxels = int(ground_truth.sum())

    union = np.logical_or(
        predicted_mask, ground_truth
    ).sum()

    dice = (
        2.0 * intersection / (predicted_voxels + ground_truth_voxels)
        if predicted_voxels + ground_truth_voxels > 0
        else 1.0
    )

    iou = (
        intersection / union
        if union > 0
        else 1.0
    )

    print("\n" + "=" * 55)
    print("PATIENT:", patient)
    print("=" * 55)
    print("Predicted voxels :", predicted_voxels)
    print("Ground truth     :", ground_truth_voxels)
    print("Intersection     :", int(intersection))
    print(f"Dice Score       : {dice:.4f} ({dice * 100:.2f}%)")
    print(f"IoU              : {iou:.4f} ({iou * 100:.2f}%)")


if __name__ == "__main__":

    print("U-NET SELECTED SCAN EVALUATION")
    print("Device:", tv.device)

    for patient in PATIENTS:
        evaluate_patient(patient)

    print("\nEvaluation completed.")

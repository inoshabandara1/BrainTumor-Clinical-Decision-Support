
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
import matplotlib.pyplot as plt

from unet_model import UNet


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_DIR
    / "segmentation-dataset"
    / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

PROGRESSION_DIR = Path(__file__).resolve().parent

OLD_CHECKPOINT = PROGRESSION_DIR / "best_unet_brats.pth"

NEW_CHECKPOINT = (
    PROGRESSION_DIR / "best_unet_brats_20epoch_5percent.pth"
)

OUTPUT_DIR = PROGRESSION_DIR / "visual_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS = [
    "BraTS-GLI-00008-000",
    "BraTS-GLI-00008-001",
]

IMAGE_SIZE = 224
THRESHOLD = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_checkpoint(model, checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


def predict_slice(model, image_slice):

    resized = cv2.resize(
        image_slice,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    tensor = torch.from_numpy(
        resized.astype(np.float32)
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probability = torch.sigmoid(output)

    prediction = (
        probability.squeeze().cpu().numpy() >= THRESHOLD
    ).astype(np.uint8)

    prediction = cv2.resize(
        prediction,
        (image_slice.shape[1], image_slice.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    return prediction


# --------------------------------------------------
# DICE SCORE
# --------------------------------------------------

def calculate_dice(prediction, ground_truth):

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction, ground_truth
    ).sum()

    denominator = prediction.sum() + ground_truth.sum()

    if denominator == 0:
        return 1.0

    return (2.0 * intersection) / denominator


# --------------------------------------------------
# VISUAL COMPARISON
# --------------------------------------------------

def visualize_patient(patient_id, old_model, new_model):

    patient_dir = DATASET_DIR / patient_id

    image_path = patient_dir / f"{patient_id}-t2f.nii.gz"
    mask_path = patient_dir / f"{patient_id}-seg.nii.gz"

    if not image_path.exists():
        raise FileNotFoundError(f"MRI file not found: {image_path}")

    if not mask_path.exists():
        raise FileNotFoundError(f"Segmentation file not found: {mask_path}")

    image = nib.load(str(image_path)).get_fdata().astype(np.float32)
    ground_truth = nib.load(str(mask_path)).get_fdata()

    # Whole-tumor mask: combine labels 1, 2 and 3
    ground_truth = (ground_truth > 0).astype(np.uint8)

    # Same Z-score normalization used in the dataset preprocessing
    image = (image - image.mean()) / (image.std() + 1e-8)

    # Select the slice containing the largest ground-truth tumor area
    slice_areas = ground_truth.sum(axis=(0, 1))
    slice_index = int(np.argmax(slice_areas))

    original_slice = image[:, :, slice_index]
    gt_slice = ground_truth[:, :, slice_index]

    old_prediction = predict_slice(old_model, original_slice)
    new_prediction = predict_slice(new_model, original_slice)

    old_dice = calculate_dice(old_prediction, gt_slice)
    new_dice = calculate_dice(new_prediction, gt_slice)

    # Display MRI using percentile-based contrast
    display_min, display_max = np.percentile(
        original_slice, [1, 99]
    )

    display_image = np.clip(
        (original_slice - display_min) /
        (display_max - display_min + 1e-8),
        0, 1
    )

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    # 1. Original MRI
    axes[0].imshow(display_image, cmap="gray")
    axes[0].set_title("Original MRI")

    # 2. Ground Truth
    axes[1].imshow(display_image, cmap="gray")
    axes[1].imshow(
        np.ma.masked_where(gt_slice == 0, gt_slice),
        cmap="Greens",
        alpha=0.65,
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Ground Truth")

    # 3. Old U-Net
    axes[2].imshow(display_image, cmap="gray")
    axes[2].imshow(
        np.ma.masked_where(old_prediction == 0, old_prediction),
        cmap="Reds",
        alpha=0.65,
        vmin=0,
        vmax=1
    )
    axes[2].set_title(f"Old U-Net\nDice: {old_dice:.4f}")

    # 4. New U-Net
    axes[3].imshow(display_image, cmap="gray")
    axes[3].imshow(
        np.ma.masked_where(new_prediction == 0, new_prediction),
        cmap="Blues",
        alpha=0.65,
        vmin=0,
        vmax=1
    )
    axes[3].set_title(f"New U-Net\nDice: {new_dice:.4f}")

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        f"{patient_id} | Slice {slice_index}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{patient_id}_comparison.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n----------------------------------------")
    print(f"Patient: {patient_id}")
    print(f"Selected slice: {slice_index}")
    print(f"Old U-Net Dice: {old_dice:.4f}")
    print(f"New U-Net Dice: {new_dice:.4f}")
    print(f"Saved image: {output_path}")
    print("----------------------------------------")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Device:", DEVICE)
    print("Loading Old U-Net...")

    old_model = UNet()
    old_model = load_checkpoint(old_model, OLD_CHECKPOINT)

    print("Loading New U-Net...")

    new_model = UNet()
    new_model = load_checkpoint(new_model, NEW_CHECKPOINT)

    print("\nStarting visual comparison...")

    for patient_id in PATIENTS:
        visualize_patient(patient_id, old_model, new_model)

    print("\nAll visual comparisons completed!")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from unet_model import UNet


# ============================================================
# PATHS
# ============================================================

DATASET_PATH = Path(
    "/mnt/c/BrainTumorProject/"
    "segmentation-dataset/"
    "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

MODEL_PATH = Path(
    "/mnt/c/BrainTumorProject/"
    "ai-model/progression/"
    "best_unet_brats.pth"
)


# ============================================================
# CONFIGURATION
# ============================================================

BASELINE_CASE = "BraTS-GLI-00008-000"
FOLLOWUP_CASE = "BraTS-GLI-00008-001"

THRESHOLD = 0.5


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Device:",
    device
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# LOAD U-NET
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

print(
    "U-Net model loaded successfully."
)


# ============================================================
# FUNCTION: CALCULATE TUMOR VOLUME
# ============================================================

def calculate_predicted_volume(
    case_id
):

    print()
    print(
        f"Processing case: {case_id}"
    )

    case_dir = (
        DATASET_PATH /
        case_id
    )

    t2f_path = (
        case_dir /
        f"{case_id}-t2f.nii.gz"
    )

    # --------------------------------------------------------
    # Load MRI
    # --------------------------------------------------------

    mri_nii = nib.load(
        t2f_path
    )

    image = mri_nii.get_fdata().astype(
        np.float32
    )

    # --------------------------------------------------------
    # Voxel size
    # --------------------------------------------------------

    voxel_size = (
        mri_nii
        .header
        .get_zooms()[:3]
    )

    voxel_volume_mm3 = (
        float(voxel_size[0])
        * float(voxel_size[1])
        * float(voxel_size[2])
    )

    # --------------------------------------------------------
    # Normalize MRI
    # --------------------------------------------------------

    mean = image.mean()

    std = image.std()

    image = (
        image - mean
    ) / (
        std + 1e-8
    )

    # --------------------------------------------------------
    # Create 3D prediction mask
    # --------------------------------------------------------

    predicted_mask = np.zeros(
        image.shape,
        dtype=np.uint8
    )

    # --------------------------------------------------------
    # Predict every slice
    # --------------------------------------------------------

    with torch.no_grad():

        for z in range(
            image.shape[2]
        ):

            image_slice = image[
                :,
                :,
                z
            ]

            image_tensor = (
                torch.from_numpy(
                    image_slice.copy()
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )

            # Resize to U-Net input size

            image_tensor = F.interpolate(
                image_tensor,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

            image_tensor = (
                image_tensor.to(device)
            )

            # U-Net prediction

            output = model(
                image_tensor
            )

            probability = torch.sigmoid(
                output
            )

            mask = (
                probability > THRESHOLD
            ).float()

            # Resize back to MRI dimensions

            mask = F.interpolate(
                mask,
                size=(
                    image.shape[0],
                    image.shape[1]
                ),
                mode="nearest"
            )

            mask = (
                mask
                .cpu()
                .squeeze()
                .numpy()
            )

            predicted_mask[
                :,
                :,
                z
            ] = (
                mask > 0
            ).astype(
                np.uint8
            )

    # --------------------------------------------------------
    # Calculate tumor voxels
    # --------------------------------------------------------

    tumor_voxels = int(
        np.sum(
            predicted_mask > 0
        )
    )

    # --------------------------------------------------------
    # Calculate volume
    # --------------------------------------------------------

    tumor_volume_mm3 = (
        tumor_voxels
        * voxel_volume_mm3
    )

    tumor_volume_ml = (
        tumor_volume_mm3
        / 1000.0
    )

    print(
        f"Tumor voxels: {tumor_voxels}"
    )

    print(
        f"Tumor volume: "
        f"{tumor_volume_ml:.2f} mL"
    )

    return tumor_volume_ml


# ============================================================
# CALCULATE BASELINE VOLUME
# ============================================================

print()
print("=" * 60)

print(
    "BASELINE ANALYSIS"
)

print("=" * 60)

baseline_volume = calculate_predicted_volume(
    BASELINE_CASE
)


# ============================================================
# CALCULATE FOLLOW-UP VOLUME
# ============================================================

print()
print("=" * 60)

print(
    "FOLLOW-UP ANALYSIS"
)

print("=" * 60)

followup_volume = calculate_predicted_volume(
    FOLLOWUP_CASE
)


# ============================================================
# PROGRESSION ANALYSIS
# ============================================================

percentage_change = (
    (
        followup_volume
        - baseline_volume
    )
    / baseline_volume
) * 100


percentage_change = round(
    percentage_change,
    2
)


# ============================================================
# CLASSIFY PROGRESSION
# ============================================================

if percentage_change > 25:

    status = (
        "Progressive Disease"
    )

elif percentage_change < -50:

    status = (
        "Positive Response"
    )

else:

    status = (
        "Stable Disease"
    )


# ============================================================
# CLINICAL DECISION SUPPORT
# ============================================================

if status == "Progressive Disease":

    message = (
        "The analysis indicates an "
        f"{percentage_change:.2f}% increase "
        "in tumor volume, classified as "
        "Progressive Disease. Clinical and "
        "radiological review is recommended."
    )

elif status == "Positive Response":

    message = (
        "The analysis indicates a "
        f"{abs(percentage_change):.2f}% reduction "
        "in tumor volume, classified as "
        "Positive Response. Clinical and "
        "radiological review is recommended "
        "to assess treatment response."
    )

else:

    message = (
        "The analysis indicates a "
        f"{percentage_change:.2f}% change "
        "in tumor volume, classified as "
        "Stable Disease. Continued clinical "
        "and radiological follow-up should "
        "be considered."
    )


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("=" * 60)

print(
    "PROGRESSION ANALYSIS RESULT"
)

print("=" * 60)

print(
    f"Baseline volume : "
    f"{baseline_volume:.2f} mL"
)

print(
    f"Follow-up volume: "
    f"{followup_volume:.2f} mL"
)

print(
    f"Percentage change: "
    f"{percentage_change:.2f}%"
)

print(
    f"Progression status: "
    f"{status}"
)

print()

print(
    "Clinical Decision Support:"
)

print(
    message
)

print()

print(
    "DISCLAIMER:"
)

print(
    "This AI output is for decision-support "
    "purposes only and must not be used as "
    "a standalone diagnosis."
)

print("=" * 60)
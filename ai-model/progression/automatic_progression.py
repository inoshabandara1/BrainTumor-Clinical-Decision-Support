from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from unet_model import UNet
from progression_engine import analyze_progression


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
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("AUTOMATIC PROGRESSION ANALYSIS")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("=" * 60)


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

print("U-Net model loaded successfully.")

print("=" * 60)


# ============================================================
# TUMOR VOLUME PREDICTION FUNCTION
# ============================================================

def predict_tumor_volume(mri_path):
    """
    Predict tumor segmentation from a T2-FLAIR MRI
    and calculate tumor volume in mL.
    """

    mri_nii = nib.load(
        mri_path
    )

    image = mri_nii.get_fdata().astype(
        np.float32
    )

    # --------------------------------------------------------
    # VOXEL SIZE
    # --------------------------------------------------------

    voxel_size = (
        mri_nii.header
        .get_zooms()[:3]
    )

    voxel_volume_mm3 = (
        voxel_size[0]
        * voxel_size[1]
        * voxel_size[2]
    )

    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------

    mean = image.mean()
    std = image.std()

    image = (
        image - mean
    ) / (
        std + 1e-8
    )

    # --------------------------------------------------------
    # CREATE 3D MASK
    # --------------------------------------------------------

    predicted_mask_3d = np.zeros(
        image.shape,
        dtype=np.uint8
    )

    # --------------------------------------------------------
    # PREDICT ALL SLICES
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

            image_tensor = torch.from_numpy(
                image_slice.copy()
            ).unsqueeze(
                0
            ).unsqueeze(
                0
            )

            image_tensor = F.interpolate(
                image_tensor,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

            image_tensor = image_tensor.to(
                device
            )

            prediction = model(
                image_tensor
            )

            prediction = torch.sigmoid(
                prediction
            )

            prediction = (
                prediction > 0.5
            ).float()

            prediction = F.interpolate(
                prediction.cpu(),
                size=(
                    image.shape[0],
                    image.shape[1]
                ),
                mode="nearest"
            )

            prediction = (
                prediction
                .squeeze()
                .numpy()
            )

            predicted_mask_3d[
                :,
                :,
                z
            ] = (
                prediction > 0
            ).astype(
                np.uint8
            )

    # --------------------------------------------------------
    # CALCULATE VOLUME
    # --------------------------------------------------------

    tumor_voxels = int(
        np.sum(
            predicted_mask_3d > 0
        )
    )

    tumor_volume_mm3 = (
        tumor_voxels
        * voxel_volume_mm3
    )

    tumor_volume_ml = (
        tumor_volume_mm3
        / 1000.0
    )

    return {
        "tumor_voxels": tumor_voxels,
        "voxel_volume_mm3": float(
            voxel_volume_mm3
        ),
        "tumor_volume_ml": float(
            tumor_volume_ml
        )
    }


# ============================================================
# SELECT BASELINE AND FOLLOW-UP CASES
# ============================================================

baseline_case = "BraTS-GLI-00008-000"

followup_case = "BraTS-GLI-00008-001"


baseline_path = (
    DATASET_PATH
    / baseline_case
    / f"{baseline_case}-t2f.nii.gz"
)

followup_path = (
    DATASET_PATH
    / followup_case
    / f"{followup_case}-t2f.nii.gz"
)


# ============================================================
# CHECK FILES
# ============================================================

if not baseline_path.exists():

    raise FileNotFoundError(
        f"Baseline MRI not found: "
        f"{baseline_path}"
    )

if not followup_path.exists():

    raise FileNotFoundError(
        f"Follow-up MRI not found: "
        f"{followup_path}"
    )


# ============================================================
# BASELINE VOLUME
# ============================================================

print()
print("=" * 60)

print(
    "BASELINE MRI ANALYSIS"
)

print("=" * 60)

print(
    "Case:",
    baseline_case
)

print(
    "Running U-Net..."
)

baseline_result = predict_tumor_volume(
    baseline_path
)

baseline_volume = (
    baseline_result[
        "tumor_volume_ml"
    ]
)

print(
    f"Baseline tumor volume: "
    f"{baseline_volume:.2f} mL"
)


# ============================================================
# FOLLOW-UP VOLUME
# ============================================================

print()
print("=" * 60)

print(
    "FOLLOW-UP MRI ANALYSIS"
)

print("=" * 60)

print(
    "Case:",
    followup_case
)

print(
    "Running U-Net..."
)

followup_result = predict_tumor_volume(
    followup_path
)

followup_volume = (
    followup_result[
        "tumor_volume_ml"
    ]
)

print(
    f"Follow-up tumor volume: "
    f"{followup_volume:.2f} mL"
)


# ============================================================
# PROGRESSION ANALYSIS
# ============================================================

print()
print("=" * 60)

print(
    "PROGRESSION ANALYSIS"
)

print("=" * 60)

progression_result = analyze_progression(
    baseline_volume,
    followup_volume
)


# ============================================================
# FINAL RESULTS
# ============================================================

print(
    f"Baseline volume: "
    f"{progression_result['baseline']:.2f} mL"
)

print(
    f"Follow-up volume: "
    f"{progression_result['followup']:.2f} mL"
)

print(
    f"Percentage change: "
    f"{progression_result['percentage_change']:.2f}%"
)

print(
    f"Progression status: "
    f"{progression_result['status']}"
)

print("=" * 60)

print(
    "Automatic progression analysis completed."
)

print("=" * 60)

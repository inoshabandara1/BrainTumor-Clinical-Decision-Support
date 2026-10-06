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
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)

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
# SELECT CASE
# ============================================================

case_id = "BraTS-GLI-00000-000"

case_dir = DATASET_PATH / case_id

t2f_path = (
    case_dir /
    f"{case_id}-t2f.nii.gz"
)

seg_path = (
    case_dir /
    f"{case_id}-seg.nii.gz"
)


# ============================================================
# LOAD MRI
# ============================================================

mri_nii = nib.load(
    t2f_path
)

image = mri_nii.get_fdata().astype(
    np.float32
)


# ============================================================
# GET VOXEL SIZE
# ============================================================

voxel_size = mri_nii.header.get_zooms()[:3]

voxel_volume_mm3 = (
    voxel_size[0]
    * voxel_size[1]
    * voxel_size[2]
)

print()
print(
    "MRI shape:",
    image.shape
)

print(
    "Voxel size:",
    voxel_size
)

print(
    "Voxel volume:",
    voxel_volume_mm3,
    "mm³"
)


# ============================================================
# NORMALIZE ENTIRE MRI VOLUME
# ============================================================

mean = image.mean()

std = image.std()

image = (
    image - mean
) / (
    std + 1e-8
)


# ============================================================
# CREATE PREDICTED 3D MASK
# ============================================================

predicted_mask_3d = np.zeros(
    image.shape,
    dtype=np.uint8
)


# ============================================================
# PREDICT EVERY SLICE
# ============================================================

print()
print(
    "Running U-Net on all slices..."
)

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
        ).unsqueeze(0).unsqueeze(0)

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

        prediction = prediction.cpu()

        # Resize prediction back to original MRI size

        prediction = F.interpolate(
            prediction,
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

        if (
            z + 1
        ) % 20 == 0:

            print(
                f"Processed "
                f"{z + 1}/"
                f"{image.shape[2]} slices"
            )


# ============================================================
# CALCULATE TUMOR VOXELS
# ============================================================

tumor_voxels = int(
    np.sum(
        predicted_mask_3d > 0
    )
)


# ============================================================
# CALCULATE VOLUME
# ============================================================

tumor_volume_mm3 = (
    tumor_voxels
    * voxel_volume_mm3
)

tumor_volume_ml = (
    tumor_volume_mm3
    / 1000.0
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 60)

print(
    "U-NET TUMOR VOLUME RESULT"
)

print("=" * 60)

print(
    "Case ID:",
    case_id
)

print(
    "Tumor voxels:",
    tumor_voxels
)

print(
    "Voxel volume:",
    f"{voxel_volume_mm3:.2f} mm³"
)

print(
    "Tumor volume:",
    f"{tumor_volume_mm3:.2f} mm³"
)

print(
    "Tumor volume:",
    f"{tumor_volume_ml:.2f} mL"
)

print("=" * 60)
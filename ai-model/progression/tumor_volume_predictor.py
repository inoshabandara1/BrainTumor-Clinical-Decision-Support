from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .unet_model import UNet


# ============================================================
# CONFIGURATION
# ============================================================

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


# ============================================================
# LOAD U-NET MODEL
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


# ============================================================
# PREDICT TUMOR VOLUME
# ============================================================

def predict_tumor_volume(mri_path):
    """
    Predict tumor segmentation from a T2-FLAIR MRI
    and calculate predicted tumor volume in mL.
    """

    mri_path = Path(mri_path)

    if not mri_path.exists():
        raise FileNotFoundError(
            f"MRI file not found: {mri_path}"
        )

    # --------------------------------------------------------
    # LOAD MRI
    # --------------------------------------------------------

    mri_nii = nib.load(
        str(mri_path)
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
        float(voxel_size[0])
        * float(voxel_size[1])
        * float(voxel_size[2])
    )

    # --------------------------------------------------------
    # NORMALIZE MRI
    # --------------------------------------------------------

    mean = image.mean()
    std = image.std()

    image = (
        image - mean
    ) / (
        std + 1e-8
    )

    # --------------------------------------------------------
    # CREATE 3D PREDICTED MASK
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
    # CALCULATE TUMOR VOLUME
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
        "voxel_volume_mm3": round(
            voxel_volume_mm3,
            4
        ),
        "tumor_volume_mm3": round(
            tumor_volume_mm3,
            2
        ),
        "tumor_volume_ml": round(
            tumor_volume_ml,
            2
        )
    }

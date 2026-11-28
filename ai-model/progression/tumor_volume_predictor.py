
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import cv2

from .unet_model import UNet


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_DIR
    / "ai-model"
    / "progression"
    / "best_unet_brats_20epoch_5percent.pth"
)

INPUT_SIZE = 224
THRESHOLD = 0.50


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD U-NET MODEL
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"U-Net checkpoint not found: {MODEL_PATH}"
    )

print("\n===== LOADING U-NET SEGMENTATION MODEL =====")

checkpoint = torch.load(
    MODEL_PATH,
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

checkpoint_epoch = checkpoint.get("epoch", "Unknown")

print("U-Net model loaded successfully!")
print("Checkpoint:", MODEL_PATH.name)
print("Checkpoint epoch:", checkpoint_epoch)
print("Device:", device)
print("Threshold:", THRESHOLD)


# ============================================================
# PREDICT TUMOR VOLUME
# ============================================================

def predict_tumor_volume(mri_path):
    """
    Predict whole-tumor segmentation from a 3D T2-FLAIR MRI
    and calculate predicted tumor volume in mL.

    Preprocessing follows the independent evaluation pipeline:
    - Volume-level Z-score normalization
    - 224 x 224 bilinear image resizing
    - Sigmoid probability
    - Threshold = 0.50
    - Nearest-neighbour binary mask resizing
    """

    mri_path = Path(mri_path)

    if not mri_path.exists():
        raise FileNotFoundError(
            f"MRI file not found: {mri_path}"
        )

    # --------------------------------------------------------
    # LOAD MRI
    # --------------------------------------------------------

    mri_nii = nib.load(str(mri_path))

    image = mri_nii.get_fdata().astype(
        np.float32
    )

    if image.ndim != 3:
        raise ValueError(
            "MRI must be a 3D NIfTI volume."
        )

    if not np.isfinite(image).all():
        raise ValueError(
            "MRI contains invalid or non-finite values."
        )

    # --------------------------------------------------------
    # VOXEL VOLUME
    # --------------------------------------------------------

    voxel_volume_mm3 = abs(
        np.linalg.det(
            mri_nii.affine[:3, :3]
        )
    )

    if voxel_volume_mm3 <= 0:
        raise ValueError(
            "Invalid MRI voxel volume."
        )

    # --------------------------------------------------------
    # Z-SCORE NORMALIZATION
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

    height, width, depth = image.shape

    predicted_mask_3d = np.zeros(
        image.shape,
        dtype=np.uint8
    )

    # --------------------------------------------------------
    # PREDICT ALL MRI SLICES
    # --------------------------------------------------------

    with torch.no_grad():

        for z in range(depth):

            image_slice = image[:, :, z]

            # Same image resizing method as evaluation
            resized_image = cv2.resize(
                image_slice,
                (INPUT_SIZE, INPUT_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            image_tensor = torch.from_numpy(
                resized_image
            ).float()

            image_tensor = (
                image_tensor
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device)
            )

            # U-Net prediction
            logits = model(image_tensor)

            probability = torch.sigmoid(logits)

            # Apply threshold at 224 x 224
            binary_prediction = (
                probability >= THRESHOLD
            ).float()

            binary_prediction = (
                binary_prediction
                .squeeze()
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

            # Resize binary mask to original MRI dimensions
            resized_prediction = cv2.resize(
                binary_prediction,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

            predicted_mask_3d[:, :, z] = (
                resized_prediction > 0
            ).astype(np.uint8)

    # --------------------------------------------------------
    # CALCULATE TUMOR VOLUME
    # --------------------------------------------------------

    tumor_voxels = int(
        np.sum(predicted_mask_3d > 0)
    )

    tumor_volume_mm3 = (
        tumor_voxels * voxel_volume_mm3
    )

    tumor_volume_ml = (
        tumor_volume_mm3 / 1000.0
    )

    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    return {
        "tumor_voxels": tumor_voxels,

        "voxel_volume_mm3": round(
            float(voxel_volume_mm3),
            4
        ),

        "tumor_volume_mm3": round(
            float(tumor_volume_mm3),
            2
        ),

        "tumor_volume_ml": round(
            float(tumor_volume_ml),
            2
        )
    }

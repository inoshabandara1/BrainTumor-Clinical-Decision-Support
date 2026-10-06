from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import matplotlib.pyplot as plt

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

OUTPUT_PATH = Path(
    "/mnt/c/BrainTumorProject/"
    "ai-model/progression/"
    "unet_prediction_result.png"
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
# LOAD MODEL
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

image = nib.load(
    t2f_path
).get_fdata().astype(
    np.float32
)


# ============================================================
# LOAD GROUND TRUTH MASK
# ============================================================

ground_truth = nib.load(
    seg_path
).get_fdata().astype(
    np.float32
)

ground_truth = (
    ground_truth > 0
).astype(
    np.float32
)


# ============================================================
# NORMALIZE MRI
# ============================================================

mean = image.mean()

std = image.std()

image = (
    image - mean
) / (
    std + 1e-8
)


# ============================================================
# SELECT A TUMOR SLICE
# ============================================================

tumor_slices = []

for z in range(
    ground_truth.shape[2]
):

    if np.sum(
        ground_truth[:, :, z]
    ) > 0:

        tumor_slices.append(z)


# Select middle tumor slice

z = tumor_slices[
    len(tumor_slices) // 2
]

print(
    "Selected slice:",
    z
)


# ============================================================
# PREPARE IMAGE
# ============================================================

image_slice = image[:, :, z]

mask_slice = ground_truth[:, :, z]


# Resize using PyTorch

image_tensor = torch.from_numpy(
    image_slice.copy()
).unsqueeze(0).unsqueeze(0)

image_tensor = torch.nn.functional.interpolate(
    image_tensor,
    size=(224, 224),
    mode="bilinear",
    align_corners=False
)

image_tensor = image_tensor.to(
    device
)


# ============================================================
# PREDICTION
# ============================================================

with torch.no_grad():

    prediction = model(
        image_tensor
    )

    prediction = torch.sigmoid(
        prediction
    )

    prediction = (
        prediction > 0.5
    ).float()


predicted_mask = (
    prediction
    .cpu()
    .squeeze()
    .numpy()
)


# ============================================================
# RESIZE GROUND TRUTH
# ============================================================

ground_truth_tensor = torch.from_numpy(
    mask_slice.copy()
).unsqueeze(0).unsqueeze(0)

ground_truth_tensor = torch.nn.functional.interpolate(
    ground_truth_tensor,
    size=(224, 224),
    mode="nearest"
)

ground_truth_resized = (
    ground_truth_tensor
    .squeeze()
    .numpy()
)


# ============================================================
# DICE SCORE
# ============================================================

intersection = (
    predicted_mask
    * ground_truth_resized
).sum()

dice = (
    2 * intersection + 1
) / (
    predicted_mask.sum()
    + ground_truth_resized.sum()
    + 1
)

print(
    f"Dice Score: {dice:.4f}"
)


# ============================================================
# CREATE OVERLAY
# ============================================================

plt.figure(
    figsize=(15, 5)
)


# ------------------------------------------------------------
# MRI
# ------------------------------------------------------------

plt.subplot(
    1,
    3,
    1
)

plt.imshow(
    image_slice,
    cmap="gray"
)

plt.title(
    f"MRI Slice {z}"
)

plt.axis(
    "off"
)


# ------------------------------------------------------------
# Ground Truth
# ------------------------------------------------------------

plt.subplot(
    1,
    3,
    2
)

plt.imshow(
    image_slice,
    cmap="gray"
)

plt.imshow(
    ground_truth_resized,
    alpha=0.4
)

plt.title(
    "Ground Truth"
)

plt.axis(
    "off"
)


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

plt.subplot(
    1,
    3,
    3
)

plt.imshow(
    image_slice,
    cmap="gray"
)

plt.imshow(
    predicted_mask,
    alpha=0.4
)

plt.title(
    f"U-Net Prediction\nDice: {dice:.4f}"
)

plt.axis(
    "off"
)


plt.tight_layout()


# ============================================================
# SAVE RESULT
# ============================================================

plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


print()
print(
    "Prediction result saved:"
)

print(
    OUTPUT_PATH
)
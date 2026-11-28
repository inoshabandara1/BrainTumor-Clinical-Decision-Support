
import nibabel as nib
import numpy as np
from pathlib import Path

root = Path(
    "segmentation-dataset/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

patient_id = "00008"

for tp in ["000", "001"]:
    folder = root / f"BraTS-GLI-{patient_id}-{tp}"
    seg_file = folder / f"BraTS-GLI-{patient_id}-{tp}-seg.nii.gz"

    image = nib.load(str(seg_file))
    data = np.asarray(image.dataobj)

    spacing = image.header.get_zooms()[:3]
    voxel_volume = np.prod(spacing)
    ml_per_voxel = voxel_volume / 1000

    label_1 = np.sum(data == 1)
    label_2 = np.sum(data == 2)
    label_3 = np.sum(data == 3)

    whole_tumor = label_1 + label_2 + label_3
    tumor_core = label_1 + label_3

    print(f"\n--- Scan {tp} ---")
    print(f"Label 1: {label_1} voxels | {label_1 * ml_per_voxel:.3f} ml")
    print(f"Label 2: {label_2} voxels | {label_2 * ml_per_voxel:.3f} ml")
    print(f"Label 3: {label_3} voxels | {label_3 * ml_per_voxel:.3f} ml")
    print(f"Whole Tumor: {whole_tumor * ml_per_voxel:.3f} ml")
    print(f"Tumor Core: {tumor_core * ml_per_voxel:.3f} ml")

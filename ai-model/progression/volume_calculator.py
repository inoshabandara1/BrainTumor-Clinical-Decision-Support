import nibabel as nib
import numpy as np


def calculate_tumor_volume(segmentation_path):
    """
    Calculate total tumor volume from a BraTS segmentation mask.

    Label 0 = background.
    Labels > 0 = tumor regions.
    """

    seg = nib.load(segmentation_path)

    data = seg.get_fdata()

    # Physical volume of one voxel in mm³
    voxel_volume_mm3 = np.prod(seg.header.get_zooms()[:3])

    # Count all non-background tumor voxels
    tumor_voxels = np.sum(data > 0)

    # Calculate total tumor volume
    tumor_volume_mm3 = tumor_voxels * voxel_volume_mm3

    # Convert mm³ to mL
    tumor_volume_ml = tumor_volume_mm3 / 1000

    return {
        "tumor_voxels": int(tumor_voxels),
        "voxel_volume_mm3": float(voxel_volume_mm3),
        "tumor_volume_mm3": float(tumor_volume_mm3),
        "tumor_volume_ml": float(tumor_volume_ml)
    }

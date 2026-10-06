import os
import csv
import nibabel as nib
import numpy as np

DATASET_PATH = (
    "/mnt/c/BrainTumorProject/segmentation-dataset/"
    "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

OUTPUT_PATH = (
    "/mnt/c/BrainTumorProject/ai-model/progression/"
    "brats_tumor_volumes.csv"
)


def calculate_volume(segmentation_path):
    seg = nib.load(segmentation_path)
    data = seg.get_fdata()

    voxel_volume_mm3 = np.prod(seg.header.get_zooms()[:3])
    tumor_voxels = np.sum(data > 0)

    volume_mm3 = tumor_voxels * voxel_volume_mm3
    volume_ml = volume_mm3 / 1000

    return int(tumor_voxels), float(volume_ml)


rows = []

for case_name in sorted(os.listdir(DATASET_PATH)):
    case_path = os.path.join(DATASET_PATH, case_name)

    if not os.path.isdir(case_path):
        continue

    seg_path = os.path.join(
        case_path,
        f"{case_name}-seg.nii.gz"
    )

    if not os.path.exists(seg_path):
        continue

    tumor_voxels, volume_ml = calculate_volume(seg_path)

    rows.append([
        case_name,
        tumor_voxels,
        round(volume_ml, 2)
    ])


with open(OUTPUT_PATH, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "case_id",
        "tumor_voxels",
        "tumor_volume_ml"
    ])

    writer.writerows(rows)


print("Volume dataset created successfully.")
print("Cases processed:", len(rows))
print("Saved to:", OUTPUT_PATH)

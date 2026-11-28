
import nibabel as nib
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(
    "segmentation-dataset/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

OUTPUT = Path("tumor_volume_analysis.csv")

folders = sorted([f for f in ROOT.iterdir() if f.is_dir()])

# Identify IDs having both -000 and -001 folders
folder_names = {f.name for f in folders}
patient_ids = sorted({
    f.name.replace("BraTS-GLI-", "").rsplit("-", 1)[0]
    for f in folders
})

pairs = [
    pid for pid in patient_ids
    if f"BraTS-GLI-{pid}-000" in folder_names
    and f"BraTS-GLI-{pid}-001" in folder_names
]

results = []

for pid in pairs:
    row = {"Patient_ID": pid}

    for tp in ["000", "001"]:
        case = f"BraTS-GLI-{pid}-{tp}"
        seg_file = ROOT / case / f"{case}-seg.nii.gz"

        if not seg_file.exists():
            row[f"Scan_{tp}_Status"] = "Missing segmentation"
            continue

        image = nib.load(str(seg_file))
        data = np.asarray(image.dataobj)

        voxel_volume = np.prod(image.header.get_zooms()[:3])
        ml_per_voxel = voxel_volume / 1000

        label1 = int(np.sum(data == 1))
        label2 = int(np.sum(data == 2))
        label3 = int(np.sum(data == 3))

        row[f"Scan_{tp}_Label1_ml"] = label1 * ml_per_voxel
        row[f"Scan_{tp}_Label2_ml"] = label2 * ml_per_voxel
        row[f"Scan_{tp}_Label3_ml"] = label3 * ml_per_voxel

        row[f"Scan_{tp}_WholeTumor_ml"] = (
            label1 + label2 + label3
        ) * ml_per_voxel

        row[f"Scan_{tp}_TumorCore_ml"] = (
            label1 + label3
        ) * ml_per_voxel

        row[f"Scan_{tp}_Status"] = "OK"

    if (
        row.get("Scan_000_Status") == "OK"
        and row.get("Scan_001_Status") == "OK"
    ):
        v0 = row["Scan_000_WholeTumor_ml"]
        v1 = row["Scan_001_WholeTumor_ml"]

        row["Volume_Difference_ml"] = v1 - v0

        row["Volume_Change_Percent"] = (
            ((v1 - v0) / v0) * 100 if v0 > 0 else None
        )

    results.append(row)

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False, float_format="%.4f")

print("\n========== ANALYSIS SUMMARY ==========")
print("Candidate patient pairs:", len(pairs))
print("Successfully analyzed:", sum(
    r.get("Scan_000_Status") == "OK"
    and r.get("Scan_001_Status") == "OK"
    for r in results
))
print("CSV saved to:", OUTPUT.resolve())
print("======================================")

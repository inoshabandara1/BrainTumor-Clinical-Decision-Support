
from pathlib import Path
import sys
import csv
import traceback

import nibabel as nib
import numpy as np
import torch
import cv2


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

SCRIPT_DIR = Path(__file__).resolve().parent

DATASET = (
    PROJECT_DIR
    / "segmentation-dataset"
    / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

CHECKPOINT_PATH = (
    SCRIPT_DIR
    / "best_unet_brats_20epoch_5percent.pth"
)

PATIENT_LIST = (
    SCRIPT_DIR
    / "independent_test_patients.txt"
)

OUTPUT_DIR = (
    SCRIPT_DIR
    / "independent_test_results"
)

THRESHOLD = 0.50
INPUT_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. IMPORT MODEL
# ============================================================

sys.path.insert(0, str(SCRIPT_DIR))

from unet_model import UNet


# ============================================================
# 3. VALIDATE INPUT FILES
# ============================================================

if not DATASET.exists():
    raise FileNotFoundError(DATASET)

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(CHECKPOINT_PATH)

if not PATIENT_LIST.exists():
    raise FileNotFoundError(PATIENT_LIST)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 4. LOAD TEST PATIENTS
# ============================================================

with open(
    PATIENT_LIST,
    "r",
    encoding="utf-8"
) as file:

    TEST_PATIENTS = [
        line.strip()
        for line in file
        if line.strip()
    ]

if len(TEST_PATIENTS) != 100:
    raise ValueError(
        f"Expected 100 patients, found {len(TEST_PATIENTS)}"
    )

if len(set(TEST_PATIENTS)) != 100:
    raise ValueError(
        "Duplicate patient IDs found in test list."
    )


# ============================================================
# 5. LOAD CHECKPOINT
# ============================================================

print("=" * 65)
print("INDEPENDENT TEST SET EVALUATION")
print("=" * 65)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("Test patients:", len(TEST_PATIENTS))
print("Threshold:", THRESHOLD)
print("Checkpoint:", CHECKPOINT_PATH.name)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = UNet(
    in_channels=1,
    out_channels=1
).to(DEVICE)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)

model.eval()

print("Model loaded successfully.")

if isinstance(checkpoint, dict):
    if "epoch" in checkpoint:
        print("Checkpoint epoch:", checkpoint["epoch"])


# ============================================================
# 6. FIND ACQUISITIONS FOR A PATIENT
# ============================================================

def find_patient_acquisitions(patient_id):

    acquisitions = sorted([
        p for p in DATASET.iterdir()
        if p.is_dir()
        and p.name.startswith(patient_id + "-")
    ])

    valid_acquisitions = []

    for folder in acquisitions:

        image_path = (
            folder / f"{folder.name}-t2f.nii.gz"
        )

        mask_path = (
            folder / f"{folder.name}-seg.nii.gz"
        )

        if image_path.exists() and mask_path.exists():
            valid_acquisitions.append(folder.name)

    return valid_acquisitions


# ============================================================
# 7. EVALUATE ONE ACQUISITION
# ============================================================

def evaluate_acquisition(acquisition_id):

    image_path = (
        DATASET
        / acquisition_id
        / f"{acquisition_id}-t2f.nii.gz"
    )

    mask_path = (
        DATASET
        / acquisition_id
        / f"{acquisition_id}-seg.nii.gz"
    )

    image_nii = nib.load(str(image_path))
    mask_nii = nib.load(str(mask_path))

    image = image_nii.get_fdata().astype(
        np.float32
    )

    mask = mask_nii.get_fdata()

    ground_truth = mask > 0

    if image.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: {acquisition_id}"
        )

    if not np.allclose(
        image_nii.affine,
        mask_nii.affine
    ):
        raise ValueError(
            f"Affine mismatch: {acquisition_id}"
        )

    # Volume-level Z-score normalization
    image = (
        image - image.mean()
    ) / (
        image.std() + 1e-8
    )

    height, width, depth = image.shape

    predicted_mask = np.zeros(
        image.shape,
        dtype=bool
    )

    # Slice-wise prediction
    with torch.no_grad():

        for z in range(depth):

            image_slice = image[:, :, z]

            resized = cv2.resize(
                image_slice,
                (INPUT_SIZE, INPUT_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            tensor = torch.from_numpy(
                resized
            ).float()

            tensor = tensor.unsqueeze(
                0
            ).unsqueeze(0).to(DEVICE)

            logits = model(tensor)

            probability = torch.sigmoid(logits)

            # Threshold at 224 x 224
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

            # Resize binary prediction to original size
            resized_prediction = cv2.resize(
                binary_prediction,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

            predicted_mask[:, :, z] = (
                resized_prediction > 0
            )

    # ========================================================
    # CONFUSION MATRIX COUNTS
    # ========================================================

    tp = int(
        np.logical_and(
            predicted_mask,
            ground_truth
        ).sum()
    )

    fp = int(
        np.logical_and(
            predicted_mask,
            ~ground_truth
        ).sum()
    )

    fn = int(
        np.logical_and(
            ~predicted_mask,
            ground_truth
        ).sum()
    )

    tn = int(
        np.logical_and(
            ~predicted_mask,
            ~ground_truth
        ).sum()
    )

    predicted_voxels = int(
        predicted_mask.sum()
    )

    ground_truth_voxels = int(
        ground_truth.sum()
    )

    # ========================================================
    # EVALUATION METRICS
    # ========================================================

    dice_denominator = (
        2 * tp + fp + fn
    )

    dice = (
        2 * tp / dice_denominator
        if dice_denominator > 0
        else 1.0
    )

    union = tp + fp + fn

    iou = (
        tp / union
        if union > 0
        else 1.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 1.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 1.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 1.0
    )

    # ========================================================
    # VOLUME CALCULATION
    # ========================================================

    voxel_volume_mm3 = abs(
        np.linalg.det(image_nii.affine[:3, :3])
    )

    voxel_volume_ml = (
        voxel_volume_mm3 / 1000.0
    )

    predicted_volume_ml = (
        predicted_voxels * voxel_volume_ml
    )

    ground_truth_volume_ml = (
        ground_truth_voxels * voxel_volume_ml
    )

    absolute_volume_error_ml = abs(
        predicted_volume_ml
        - ground_truth_volume_ml
    )

    signed_volume_error_ml = (
        predicted_volume_ml
        - ground_truth_volume_ml
    )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return {
        "acquisition_id": acquisition_id,
        "status": "Success",
        "threshold": THRESHOLD,

        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,

        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,

        "predicted_voxels": predicted_voxels,
        "ground_truth_voxels": ground_truth_voxels,

        "predicted_volume_ml": predicted_volume_ml,
        "ground_truth_volume_ml": ground_truth_volume_ml,

        "absolute_volume_error_ml": absolute_volume_error_ml,
        "signed_volume_error_ml": signed_volume_error_ml,

        "voxel_volume_mm3": voxel_volume_mm3,
        "slices": depth
    }


# ============================================================
# 8. EVALUATE ALL 100 PATIENTS
# ============================================================

all_results = []
failed_results = []

successful_patients = 0
successful_acquisitions = 0

print("\nStarting independent evaluation...\n")

for index, patient_id in enumerate(
    TEST_PATIENTS,
    start=1
):

    print("=" * 65)

    print(
        f"[{index}/{len(TEST_PATIENTS)}] "
        f"Patient: {patient_id}"
    )

    acquisitions = find_patient_acquisitions(
        patient_id
    )

    if not acquisitions:

        print("WARNING: No valid acquisitions found.")

        failed_results.append({
            "patient_id": patient_id,
            "acquisition_id": "",
            "error": "No valid MRI/segmentation acquisition found"
        })

        continue

    patient_success = False

    for acquisition_id in acquisitions:

        print(
            "Evaluating acquisition:",
            acquisition_id
        )

        try:

            result = evaluate_acquisition(
                acquisition_id
            )

            result["patient_id"] = patient_id

            all_results.append(result)

            successful_acquisitions += 1
            patient_success = True

            print(
                f"Dice: {result['dice']:.4f} | "
                f"IoU: {result['iou']:.4f} | "
                f"Precision: {result['precision']:.4f} | "
                f"Recall: {result['recall']:.4f}"
            )

        except Exception as error:

            print(
                "ERROR:",
                str(error)
            )

            failed_results.append({
                "patient_id": patient_id,
                "acquisition_id": acquisition_id,
                "error": str(error)
            })

    if patient_success:
        successful_patients += 1


# ============================================================
# 9. SAVE PATIENT / ACQUISITION RESULTS
# ============================================================

if all_results:

    results_path = (
        OUTPUT_DIR
        / "independent_test_detailed_results.csv"
    )

    fieldnames = list(
        all_results[0].keys()
    )

    with open(
        results_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\nDetailed results saved:")
    print(results_path)


# ============================================================
# 10. OVERALL METRICS
# ============================================================

if all_results:

    # Macro averages: each acquisition receives equal weight
    metric_names = [
        "dice",
        "iou",
        "precision",
        "recall",
        "specificity"
    ]

    summary = {}

    for metric in metric_names:

        values = np.array(
            [r[metric] for r in all_results],
            dtype=np.float64
        )

        summary[f"macro_mean_{metric}"] = float(
            np.mean(values)
        )

        summary[f"macro_std_{metric}"] = float(
            np.std(values)
        )

    # Micro metrics: combine voxel counts across acquisitions
    total_tp = sum(r["tp"] for r in all_results)
    total_fp = sum(r["fp"] for r in all_results)
    total_fn = sum(r["fn"] for r in all_results)
    total_tn = sum(r["tn"] for r in all_results)

    total_predicted = sum(
        r["predicted_voxels"]
        for r in all_results
    )

    total_gt = sum(
        r["ground_truth_voxels"]
        for r in all_results
    )

    micro_dice = (
        2 * total_tp / (2 * total_tp + total_fp + total_fn)
        if (2 * total_tp + total_fp + total_fn) > 0
        else 1.0
    )

    micro_iou = (
        total_tp / (total_tp + total_fp + total_fn)
        if (total_tp + total_fp + total_fn) > 0
        else 1.0
    )

    micro_precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0
        else 1.0
    )

    micro_recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) > 0
        else 1.0
    )

    micro_specificity = (
        total_tn / (total_tn + total_fp)
        if (total_tn + total_fp) > 0
        else 1.0
    )

    summary.update({
        "micro_dice": micro_dice,
        "micro_iou": micro_iou,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_specificity": micro_specificity,

        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_tn": total_tn,

        "total_predicted_voxels": total_predicted,
        "total_ground_truth_voxels": total_gt,

        "successful_patients": successful_patients,
        "successful_acquisitions": successful_acquisitions,
        "failed_cases": len(failed_results),

        "threshold": THRESHOLD,
        "checkpoint": CHECKPOINT_PATH.name
    })

    summary_path = (
        OUTPUT_DIR
        / "independent_test_summary.csv"
    )

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["Metric", "Value"])

        for key, value in summary.items():
            writer.writerow([key, value])

    print("\nSummary saved:")
    print(summary_path)


# ============================================================
# 11. SAVE FAILED CASES
# ============================================================

if failed_results:

    failed_path = (
        OUTPUT_DIR
        / "failed_cases.csv"
    )

    with open(
        failed_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "patient_id",
                "acquisition_id",
                "error"
            ]
        )

        writer.writeheader()
        writer.writerows(failed_results)

    print("\nFailed cases saved:")
    print(failed_path)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("INDEPENDENT TEST EVALUATION COMPLETED")
print("=" * 65)

print("Selected unique patients:", len(TEST_PATIENTS))
print("Successful patients:", successful_patients)
print("Successful acquisitions:", successful_acquisitions)
print("Failed cases:", len(failed_results))

if all_results:

    print("\nOVERALL MACRO RESULTS")

    for metric in metric_names:

        print(
            f"{metric.upper():15s}: "
            f"{summary[f'macro_mean_{metric}']:.4f} "
            f"+/- {summary[f'macro_std_{metric}']:.4f}"
        )

    print("\nOVERALL MICRO RESULTS")

    print(f"Dice        : {micro_dice:.4f}")
    print(f"IoU         : {micro_iou:.4f}")
    print(f"Precision   : {micro_precision:.4f}")
    print(f"Recall      : {micro_recall:.4f}")
    print(f"Specificity : {micro_specificity:.4f}")

print("\nOutput folder:")
print(OUTPUT_DIR)

print("=" * 65)

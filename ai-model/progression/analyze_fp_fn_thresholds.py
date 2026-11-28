
from pathlib import Path
import csv

import cv2
import nibabel as nib
import numpy as np
import torch

from unet_model import UNet


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
PROGRESSION_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_DIR
    / "segmentation-dataset"
    / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

OLD_CHECKPOINT = PROGRESSION_DIR / "best_unet_brats.pth"

NEW_CHECKPOINT = (
    PROGRESSION_DIR / "best_unet_brats_20epoch_5percent.pth"
)

OUTPUT_DIR = PROGRESSION_DIR / "fp_fn_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS = [
    "BraTS-GLI-00008-000",
    "BraTS-GLI-00008-001",
]

THRESHOLDS = [0.25, 0.35, 0.50, 0.65, 0.75]

IMAGE_SIZE = 224

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(checkpoint_path):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = UNet()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    elif "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# LOAD MRI AND GROUND TRUTH
# ============================================================

def load_patient(patient_id):

    patient_dir = DATASET_DIR / patient_id

    image_path = patient_dir / f"{patient_id}-t2f.nii.gz"
    mask_path = patient_dir / f"{patient_id}-seg.nii.gz"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    image = nib.load(
        str(image_path)
    ).get_fdata().astype(np.float32)

    ground_truth = nib.load(
        str(mask_path)
    ).get_fdata()

    # Combine tumor labels 1, 2 and 3
    ground_truth = (
        ground_truth > 0
    ).astype(np.uint8)

    # Z-score normalization
    image = (
        image - image.mean()
    ) / (image.std() + 1e-8)

    if image.shape != ground_truth.shape:
        raise ValueError("MRI and mask dimensions do not match.")

    return image, ground_truth


# ============================================================
# GENERATE PROBABILITY VOLUME
# ============================================================

def predict_probability_volume(model, image):

    height, width, depth = image.shape

    probability_volume = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, depth),
        dtype=np.float32
    )

    with torch.no_grad():

        for z in range(depth):

            image_slice = image[:, :, z]

            resized = cv2.resize(
                image_slice,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            tensor = torch.from_numpy(
                resized.astype(np.float32)
            ).unsqueeze(0).unsqueeze(0).to(DEVICE)

            output = model(tensor)

            probability = torch.sigmoid(output)

            probability = (
                probability.squeeze().cpu().numpy()
            )

            probability_volume[:, :, z] = probability

    return probability_volume


# ============================================================
# THRESHOLD AND RESIZE BINARY MASK
# ============================================================

def create_prediction(probability_volume, threshold, original_shape):

    height, width, depth = original_shape

    # Threshold at 224 x 224 first
    prediction_224 = (
        probability_volume >= threshold
    ).astype(np.uint8)

    # Resize binary masks using nearest-neighbour
    prediction = np.zeros(
        (height, width, depth),
        dtype=np.uint8
    )

    for z in range(depth):

        prediction[:, :, z] = cv2.resize(
            prediction_224[:, :, z],
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    return prediction


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(prediction, ground_truth):

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    tp = int(
        np.logical_and(prediction, ground_truth).sum()
    )

    fp = int(
        np.logical_and(prediction, ~ground_truth).sum()
    )

    fn = int(
        np.logical_and(~prediction, ground_truth).sum()
    )

    tn = int(
        np.logical_and(~prediction, ~ground_truth).sum()
    )

    dice_denominator = (2 * tp) + fp + fn
    iou_denominator = tp + fp + fn

    dice = (
        (2 * tp) / dice_denominator
        if dice_denominator else 1.0
    )

    iou = (
        tp / iou_denominator
        if iou_denominator else 1.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    print("=" * 65)
    print("U-NET FALSE POSITIVE / FALSE NEGATIVE ANALYSIS")
    print("=" * 65)

    print("Device:", DEVICE)

    print("\nLoading Old U-Net...")
    old_model = load_model(OLD_CHECKPOINT)

    print("Loading New U-Net...")
    new_model = load_model(NEW_CHECKPOINT)

    models = {
        "Old U-Net": old_model,
        "New U-Net": new_model,
    }

    results = []

    for patient_id in PATIENTS:

        print("\n" + "=" * 65)
        print("PATIENT:", patient_id)
        print("=" * 65)

        image, ground_truth = load_patient(patient_id)

        print("MRI shape:", image.shape)
        print(
            "Ground Truth tumor voxels:",
            int(ground_truth.sum())
        )

        for model_name, model in models.items():

            print(f"\nGenerating predictions: {model_name}")

            probability_volume = predict_probability_volume(
                model,
                image
            )

            for threshold in THRESHOLDS:

                prediction = create_prediction(
                    probability_volume,
                    threshold,
                    image.shape
                )

                metrics = calculate_metrics(
                    prediction,
                    ground_truth
                )

                row = {
                    "Patient": patient_id,
                    "Model": model_name,
                    "Threshold": threshold,
                    **metrics,
                }

                results.append(row)

                print(
                    f"Threshold={threshold:.2f} | "
                    f"Dice={metrics['Dice']:.4f} | "
                    f"IoU={metrics['IoU']:.4f} | "
                    f"Precision={metrics['Precision']:.4f} | "
                    f"Recall={metrics['Recall']:.4f} | "
                    f"FP={metrics['FP']:,} | "
                    f"FN={metrics['FN']:,}"
                )

    # ========================================================
    # SAVE CSV
    # ========================================================

    csv_path = (
        OUTPUT_DIR / "fp_fn_threshold_results.csv"
    )

    fieldnames = [
        "Patient",
        "Model",
        "Threshold",
        "TP",
        "FP",
        "FN",
        "TN",
        "Dice",
        "IoU",
        "Precision",
        "Recall",
        "Specificity",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # ========================================================
    # BEST DICE THRESHOLD
    # ========================================================

    print("\n" + "=" * 65)
    print("BEST DICE THRESHOLD PER SELECTED SCAN")
    print("=" * 65)

    for patient_id in PATIENTS:

        for model_name in models:

            matching = [
                row for row in results
                if row["Patient"] == patient_id
                and row["Model"] == model_name
            ]

            best = max(
                matching,
                key=lambda row: row["Dice"]
            )

            print(
                f"{patient_id} | {model_name} | "
                f"Threshold={best['Threshold']:.2f} | "
                f"Dice={best['Dice']:.4f}"
            )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("CSV saved:", csv_path)


if __name__ == "__main__":
    main()

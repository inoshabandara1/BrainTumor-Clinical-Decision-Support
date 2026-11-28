
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
import matplotlib.pyplot as plt


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "segmentation-dataset"
    / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

CHECKPOINT_PATH = (
    SCRIPT_DIR / "best_unet_brats_20epoch_5percent.pth"
)

OUTPUT_DIR = (
    SCRIPT_DIR / "fp_fn_analysis" / "heatmaps"
)

PATIENTS = [
    "BraTS-GLI-00008-000",
    "BraTS-GLI-00008-001",
]

THRESHOLDS = [0.50, 0.75]

INPUT_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# 2. IMPORT U-NET MODEL
# ==================================================

sys.path.insert(0, str(SCRIPT_DIR))

from unet_model import UNet


# ==================================================
# 3. LOAD MODEL
# ==================================================

def load_model():

    print("\nLoading U-Net model...")

    model = UNet(
        in_channels=1,
        out_channels=1
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print("Device:", DEVICE)

    return model


# ==================================================
# 4. FIND PATIENT FILES
# ==================================================

def find_patient_files(patient_id):

    image_files = list(
        DATASET_DIR.rglob(
            f"{patient_id}-t2f.nii.gz"
        )
    )

    mask_files = list(
        DATASET_DIR.rglob(
            f"{patient_id}-seg.nii.gz"
        )
    )

    if not image_files:
        raise FileNotFoundError(
            f"MRI file not found: {patient_id}"
        )

    if not mask_files:
        raise FileNotFoundError(
            f"Segmentation file not found: {patient_id}"
        )

    return image_files[0], mask_files[0]


# ==================================================
# 5. LOAD MRI AND GROUND TRUTH
# ==================================================

def load_patient_data(patient_id):

    image_path, mask_path = find_patient_files(
        patient_id
    )

    image_nii = nib.load(str(image_path))
    mask_nii = nib.load(str(mask_path))

    image = image_nii.get_fdata().astype(
        np.float32
    )

    mask = mask_nii.get_fdata()

    # Whole Tumor: labels 1, 2, 3
    ground_truth = (
        mask > 0
    ).astype(np.uint8)

    # Volume-level Z-score normalization
    mean = image.mean()
    std = image.std()

    image = (
        image - mean
    ) / (std + 1e-8)

    if image.shape != ground_truth.shape:
        raise ValueError(
            "MRI and Ground Truth shapes do not match."
        )

    print(f"\nPatient: {patient_id}")
    print("MRI shape:", image.shape)
    print("GT shape:", ground_truth.shape)
    print(
        "GT tumor voxels:",
        int(ground_truth.sum())
    )

    return image, ground_truth


# ==================================================
# 6. PREDICT COMPLETE MRI VOLUME
# ==================================================

def predict_probability_volume(model, image):

    height, width, depth = image.shape

    probability_volume = np.zeros(
        (INPUT_SIZE, INPUT_SIZE, depth),
        dtype=np.float32
    )

    print("Generating prediction...")

    with torch.no_grad():

        for z in range(depth):

            slice_image = image[:, :, z]

            resized = cv2.resize(
                slice_image,
                (INPUT_SIZE, INPUT_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            tensor = torch.from_numpy(
                resized
            ).float()

            tensor = tensor.unsqueeze(0).unsqueeze(0)

            tensor = tensor.to(DEVICE)

            logits = model(tensor)

            probabilities = torch.sigmoid(
                logits
            )

            probability_volume[:, :, z] = (
                probabilities
                .squeeze()
                .cpu()
                .numpy()
            )

            if (z + 1) % 25 == 0:
                print(
                    f"Processed slices: {z + 1}/{depth}"
                )

    print("Prediction completed.")

    return probability_volume


# ==================================================
# 7. CREATE BINARY PREDICTION
# ==================================================

def create_prediction(
    probability_volume,
    threshold,
    original_shape
):

    height, width, depth = original_shape

    prediction = np.zeros(
        original_shape,
        dtype=np.uint8
    )

    for z in range(depth):

        # Threshold at 224 x 224
        binary_slice = (
            probability_volume[:, :, z] >= threshold
        ).astype(np.uint8)

        # Resize binary mask to original size
        resized_mask = cv2.resize(
            binary_slice,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        prediction[:, :, z] = resized_mask

    return prediction


# ==================================================
# 8. CALCULATE TP / FP / FN
# ==================================================

def calculate_confusion_masks(
    prediction,
    ground_truth
):

    tp = (
        (prediction == 1)
        & (ground_truth == 1)
    )

    fp = (
        (prediction == 1)
        & (ground_truth == 0)
    )

    fn = (
        (prediction == 0)
        & (ground_truth == 1)
    )

    return tp, fp, fn


# ==================================================
# 9. CREATE RGB HEATMAP OVERLAY
# ==================================================

def create_rgb_overlay(
    original_slice,
    tp_slice,
    fp_slice,
    fn_slice
):

    overlay = np.zeros(
        (*original_slice.shape, 3),
        dtype=np.float32
    )

    # Green = True Positive
    overlay[tp_slice] = [0, 1, 0]

    # Red = False Positive
    overlay[fp_slice] = [1, 0, 0]

    # Yellow = False Negative
    overlay[fn_slice] = [1, 1, 0]

    return overlay


# ==================================================
# 10. CREATE FP / FN HEATMAP
# ==================================================

def create_heatmap(
    patient_id,
    image,
    ground_truth,
    probability_volume,
    slice_index
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    original_slice = image[:, :, slice_index]

    gt_slice = ground_truth[:, :, slice_index]

    # ----------------------------------------------
    # CORRECTED: 3 ROWS x 3 COLUMNS
    # ----------------------------------------------

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(16, 14)
    )

    fig.suptitle(
        f"FP / FN Analysis - {patient_id} "
        f"| Slice {slice_index}",
        fontsize=15,
        fontweight="bold"
    )

    # ----------------------------------------------
    # ROW 1: ORIGINAL / GT / PROBABILITY
    # ----------------------------------------------

    axes[0, 0].imshow(
        original_slice,
        cmap="gray"
    )

    axes[0, 0].set_title(
        "Original MRI"
    )

    axes[0, 1].imshow(
        original_slice,
        cmap="gray"
    )

    axes[0, 1].imshow(
        gt_slice,
        cmap="Greens",
        alpha=0.55
    )

    axes[0, 1].set_title(
        "Ground Truth"
    )

    probability = cv2.resize(
        probability_volume[:, :, slice_index],
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_LINEAR
    )

    axes[0, 2].imshow(
        probability,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[0, 2].set_title(
        "Prediction Probability"
    )

    # ----------------------------------------------
    # ROW 2 AND ROW 3:
    # THRESHOLD 0.50 AND 0.75
    # ----------------------------------------------

    for row, threshold in enumerate(
        THRESHOLDS,
        start=1
    ):

        print(
            f"Creating heatmap for threshold {threshold}"
        )

        prediction_volume = create_prediction(
            probability_volume,
            threshold,
            image.shape
        )

        tp, fp, fn = calculate_confusion_masks(
            prediction_volume,
            ground_truth
        )

        tp_slice = tp[:, :, slice_index]
        fp_slice = fp[:, :, slice_index]
        fn_slice = fn[:, :, slice_index]

        # Calculate volume-level Dice
        tp_count = int(tp.sum())
        fp_count = int(fp.sum())
        fn_count = int(fn.sum())

        dice = (
            2 * tp_count
            / (
                2 * tp_count
                + fp_count
                + fn_count
                + 1e-8
            )
        )

        precision = (
            tp_count
            / (tp_count + fp_count + 1e-8)
        )

        recall = (
            tp_count
            / (tp_count + fn_count + 1e-8)
        )

        print(
            f"Threshold {threshold:.2f} | "
            f"Dice: {dice:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f}"
        )

        # Create combined TP / FP / FN overlay
        overlay = create_rgb_overlay(
            original_slice,
            tp_slice,
            fp_slice,
            fn_slice
        )

        # ------------------------------------------
        # COLUMN 1: COMBINED HEATMAP
        # ------------------------------------------

        axes[row, 0].imshow(
            original_slice,
            cmap="gray"
        )

        axes[row, 0].imshow(
            overlay,
            alpha=0.65
        )

        axes[row, 0].set_title(
            f"Threshold {threshold:.2f} | "
            f"Dice {dice:.4f}"
        )

        # ------------------------------------------
        # COLUMN 2: FALSE POSITIVES
        # ------------------------------------------

        axes[row, 1].imshow(
            original_slice,
            cmap="gray"
        )

        axes[row, 1].imshow(
            fp_slice,
            cmap="Reds",
            alpha=0.7
        )

        axes[row, 1].set_title(
            f"False Positives - {threshold:.2f}"
        )

        # ------------------------------------------
        # COLUMN 3: FALSE NEGATIVES
        # ------------------------------------------

        axes[row, 2].imshow(
            original_slice,
            cmap="gray"
        )

        axes[row, 2].imshow(
            fn_slice,
            cmap="Wistia",
            alpha=0.7
        )

        axes[row, 2].set_title(
            f"False Negatives - {threshold:.2f}"
        )

    # ----------------------------------------------
    # FINAL FIGURE SETTINGS
    # ----------------------------------------------

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    output_path = (
        OUTPUT_DIR
        / f"{patient_id}_FP_FN_heatmap.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nHeatmap saved successfully:")
    print(output_path)


# ==================================================
# 11. MAIN EXECUTION
# ==================================================

def main():

    print("=" * 60)
    print("U-NET FP / FN HEATMAP ANALYSIS")
    print("=" * 60)

    print("Dataset:", DATASET_DIR)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Output:", OUTPUT_DIR)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = load_model()

    for patient_id in PATIENTS:

        print("\n" + "=" * 60)
        print("Processing:", patient_id)
        print("=" * 60)

        image, ground_truth = load_patient_data(
            patient_id
        )

        probability_volume = predict_probability_volume(
            model,
            image
        )

        # Select slice with largest GT tumor area
        tumor_areas = ground_truth.sum(
            axis=(0, 1)
        )

        slice_index = int(
            np.argmax(tumor_areas)
        )

        print(
            "Selected slice:",
            slice_index
        )

        create_heatmap(
            patient_id,
            image,
            ground_truth,
            probability_volume,
            slice_index
        )

    print("\n" + "=" * 60)
    print("HEATMAP GENERATION COMPLETED")
    print("Output folder:", OUTPUT_DIR)
    print("=" * 60)


# ==================================================
# 12. RUN
# ==================================================

if __name__ == "__main__":
    main()

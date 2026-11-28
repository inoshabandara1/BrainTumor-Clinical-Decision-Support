import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
BRISC_DIR = ROOT / "ai-model" / "brisc"
sys.path.insert(0, str(BRISC_DIR))

from brisc_dataset import BRISCDataset
from brisc_unet_model import BRISCUNet

VALIDATION_CSV = ROOT / "ai-model" / "brisc_splits" / "validation.csv"
CHECKPOINT_PATH = BRISC_DIR / "outputs" / "best_brisc_unet.pth"

OUTPUT_DIR = BRISC_DIR / "evaluation" / "threshold_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
BATCH_SIZE = 2

THRESHOLDS = [
    0.70, 0.75, 0.80, 0.85, 0.90
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():

    print("Device:", DEVICE)

    for path in [VALIDATION_CSV, CHECKPOINT_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    validation_df = pd.read_csv(VALIDATION_CSV)

    if len(validation_df) != 787:
        raise ValueError(
            f"Expected 787 validation samples, found {len(validation_df)}"
        )

    dataset = BRISCDataset(
        csv_file=VALIDATION_CSV,
        image_size=IMAGE_SIZE,
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    model = BRISCUNet(
        in_channels=3,
        out_channels=1,
        base_filters=8
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint epoch:", checkpoint["epoch"])
    print("Validation samples:", len(dataset))
    print("Evaluating thresholds:", THRESHOLDS)

    # Store probability maps and ground-truth masks
    all_probabilities = []
    all_masks = []

    with torch.no_grad():
        for batch_index, (images, masks) in enumerate(loader):

            images = images.to(DEVICE)

            logits = model(images)
            probabilities = torch.sigmoid(logits).cpu().numpy()

            all_probabilities.append(probabilities)
            all_masks.append(masks.numpy())

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Processed batches: {batch_index + 1}/{len(loader)}"
                )

    probabilities = np.concatenate(all_probabilities, axis=0)
    masks = np.concatenate(all_masks, axis=0)

    print("Probability shape:", probabilities.shape)
    print("Mask shape:", masks.shape)

    classes = validation_df["class"].astype(str).str.lower().to_numpy()

    results = []

    for threshold in THRESHOLDS:

        predictions = (probabilities >= threshold).astype(np.uint8)
        ground_truth = masks.astype(np.uint8)

        tp = np.logical_and(predictions == 1, ground_truth == 1).sum()
        fp = np.logical_and(predictions == 1, ground_truth == 0).sum()
        fn = np.logical_and(predictions == 0, ground_truth == 1).sum()

        pixel_dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        pixel_iou = tp / (tp + fp + fn + 1e-8)

        per_image_tp = np.logical_and(
            predictions == 1, ground_truth == 1
        ).sum(axis=(1, 2, 3))

        per_image_fp = np.logical_and(
            predictions == 1, ground_truth == 0
        ).sum(axis=(1, 2, 3))

        per_image_fn = np.logical_and(
            predictions == 0, ground_truth == 1
        ).sum(axis=(1, 2, 3))

        per_image_dice = (
            2 * per_image_tp /
            (2 * per_image_tp + per_image_fp + per_image_fn + 1e-8)
        )

        per_image_iou = (
            per_image_tp /
            (per_image_tp + per_image_fp + per_image_fn + 1e-8)
        )

        results.append({
            "threshold": threshold,
            "mean_dice": per_image_dice.mean(),
            "mean_iou": per_image_iou.mean(),
            "pixel_dice": pixel_dice,
            "pixel_iou": pixel_iou,
            "precision": tp / (tp + fp + 1e-8),
            "recall": tp / (tp + fn + 1e-8),
            "total_tp": int(tp),
            "total_fp": int(fp),
            "total_fn": int(fn)
        })

        # Glioma-specific metrics
        gl_indices = np.where(classes == "gl")[0]

        if len(gl_indices) > 0:
            gl_dice = per_image_dice[gl_indices].mean()
            results[-1]["gl_mean_dice"] = gl_dice
        else:
            results[-1]["gl_mean_dice"] = np.nan

        print(
            f"Threshold {threshold:.2f} | "
            f"Mean Dice: {per_image_dice.mean():.4f} | "
            f"Pixel Dice: {pixel_dice:.4f} | "
            f"GL Dice: {results[-1]['gl_mean_dice']:.4f}"
        )

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "validation_threshold_results.csv",
        index=False
    )

    print("\n" + "=" * 85)
    print("VALIDATION THRESHOLD COMPARISON")
    print("=" * 85)

    print(
        result_df[
            [
                "threshold",
                "mean_dice",
                "mean_iou",
                "pixel_dice",
                "pixel_iou",
                "precision",
                "recall",
                "gl_mean_dice"
            ]
        ].round(4).to_string(index=False)
    )

    best_row = result_df.loc[result_df["gl_mean_dice"].idxmax()]

    print("\nBEST THRESHOLD BASED ON GL MEAN DICE:")
    print("Threshold:", best_row["threshold"])
    print("GL Mean Dice:", round(best_row["gl_mean_dice"], 4))
    print("Overall Mean Dice:", round(best_row["mean_dice"], 4))
    print("Pixel Dice:", round(best_row["pixel_dice"], 4))

    print("\nResults saved to:", OUTPUT_DIR)
    print("\nVALIDATION THRESHOLD ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

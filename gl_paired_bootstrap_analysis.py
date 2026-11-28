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

CSV_PATH = ROOT / "ai-model" / "brisc_splits" / "validation.csv"
CHECKPOINT_PATH = BRISC_DIR / "outputs" / "best_brisc_unet.pth"
OUTPUT_DIR = BRISC_DIR / "evaluation" / "threshold_analysis"

IMAGE_SIZE = 256
BATCH_SIZE = 2
THRESHOLDS = [0.75, 0.80]
BOOTSTRAP_ITERATIONS = 5000
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dice_iou_counts(tp, fp, fn):
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return dice, iou


def bootstrap_analysis(records, group_name, rng):
    n = len(records)

    dice75 = np.array([r["dice75"] for r in records])
    dice80 = np.array([r["dice80"] for r in records])

    tp75 = np.array([r["tp75"] for r in records])
    fp75 = np.array([r["fp75"] for r in records])
    fn75 = np.array([r["fn75"] for r in records])

    tp80 = np.array([r["tp80"] for r in records])
    fp80 = np.array([r["fp80"] for r in records])
    fn80 = np.array([r["fn80"] for r in records])

    differences = dice80 - dice75

    improved = int(np.sum(differences > 1e-10))
    worsened = int(np.sum(differences < -1e-10))
    unchanged = n - improved - worsened

    # Paired bootstrap for per-image mean Dice difference.
    indices = rng.integers(
        0, n, size=(BOOTSTRAP_ITERATIONS, n)
    )

    bootstrap_mean_diffs = differences[indices].mean(axis=1)

    dice_ci_low, dice_ci_high = np.percentile(
        bootstrap_mean_diffs, [2.5, 97.5]
    )

    # Paired bootstrap for pixel-aggregated Dice difference.
    b_tp75 = tp75[indices].sum(axis=1)
    b_fp75 = fp75[indices].sum(axis=1)
    b_fn75 = fn75[indices].sum(axis=1)

    b_tp80 = tp80[indices].sum(axis=1)
    b_fp80 = fp80[indices].sum(axis=1)
    b_fn80 = fn80[indices].sum(axis=1)

    pixel_dice75 = (
        2 * b_tp75 / (2 * b_tp75 + b_fp75 + b_fn75 + 1e-8)
    )
    pixel_dice80 = (
        2 * b_tp80 / (2 * b_tp80 + b_fp80 + b_fn80 + 1e-8)
    )

    pixel_diffs = pixel_dice80 - pixel_dice75

    pixel_ci_low, pixel_ci_high = np.percentile(
        pixel_diffs, [2.5, 97.5]
    )

    return {
        "group": group_name,
        "samples": n,
        "mean_dice_075": dice75.mean(),
        "mean_dice_080": dice80.mean(),
        "mean_dice_difference": differences.mean(),
        "dice_ci_95_low": dice_ci_low,
        "dice_ci_95_high": dice_ci_high,
        "improved_samples": improved,
        "worsened_samples": worsened,
        "unchanged_samples": unchanged,
        "pixel_dice_075": dice_iou_counts(
            tp75.sum(), fp75.sum(), fn75.sum()
        )[0],
        "pixel_dice_080": dice_iou_counts(
            tp80.sum(), fp80.sum(), fn80.sum()
        )[0],
        "pixel_dice_difference": (
            dice_iou_counts(tp80.sum(), fp80.sum(), fn80.sum())[0]
            - dice_iou_counts(tp75.sum(), fp75.sum(), fn75.sum())[0]
        ),
        "pixel_dice_ci_95_low": pixel_ci_low,
        "pixel_dice_ci_95_high": pixel_ci_high
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)

    df = pd.read_csv(CSV_PATH)
    classes = df["class"].astype(str).str.lower().to_numpy()

    dataset = BRISCDataset(
        csv_file=CSV_PATH,
        image_size=IMAGE_SIZE,
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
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

    print("Loaded checkpoint epoch:", checkpoint.get("epoch", "Unknown"))
    print("Validation samples:", len(dataset))

    gl_records = []
    sample_index = 0

    with torch.no_grad():
        for batch_index, (images, masks) in enumerate(loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            probabilities = torch.sigmoid(model(images)).cpu().numpy()
            masks = masks.cpu().numpy()

            for i in range(len(images)):
                if classes[sample_index] == "gl":
                    gt = masks[i, 0] >= 0.5
                    prob = probabilities[i, 0]

                    record = {
                        "gt_area": int(gt.sum()),
                        "metrics": {}
                    }

                    for threshold in THRESHOLDS:
                        pred = prob >= threshold

                        tp = int(np.logical_and(pred, gt).sum())
                        fp = int(np.logical_and(pred, ~gt).sum())
                        fn = int(np.logical_and(~pred, gt).sum())

                        dice, iou = dice_iou_counts(tp, fp, fn)

                        record["metrics"][threshold] = {
                            "dice": dice,
                            "iou": iou,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn
                        }

                    gl_records.append(record)

                sample_index += 1

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Processed {batch_index + 1}/{len(loader)} batches"
                )

    # Recreate the same relative GL size groups.
    areas = np.array([r["gt_area"] for r in gl_records])
    q1, q2 = np.quantile(areas, [1/3, 2/3])

    print("\nGL size boundaries:")
    print(f"Small: <= {q1:.0f} pixels")
    print(f"Medium: {q1:.0f} to {q2:.0f} pixels")
    print(f"Large: > {q2:.0f} pixels")

    for record in gl_records:
        area = record["gt_area"]

        if area <= q1:
            record["group"] = "Small"
        elif area <= q2:
            record["group"] = "Medium"
        else:
            record["group"] = "Large"

    # Prepare paired per-image metrics.
    prepared = []

    for record in gl_records:
        item = {
            "group": record["group"],
            "dice75": record["metrics"][0.75]["dice"],
            "dice80": record["metrics"][0.80]["dice"]
        }

        for threshold, suffix in [(0.75, "75"), (0.80, "80")]:
            for metric in ["tp", "fp", "fn"]:
                item[f"{metric}{suffix}"] = record["metrics"][threshold][metric]

        prepared.append(item)

    rng = np.random.default_rng(SEED)
    results = []

    for group in ["All GL", "Small", "Medium", "Large"]:
        if group == "All GL":
            group_records = prepared
        else:
            group_records = [
                r for r in prepared if r["group"] == group
            ]

        results.append(
            bootstrap_analysis(group_records, group, rng)
        )

    results_df = pd.DataFrame(results)

    print("\nPAIRED BOOTSTRAP RESULTS")
    print("=" * 120)
    print(results_df.round(5).to_string(index=False))

    output_path = OUTPUT_DIR / "gl_paired_bootstrap_threshold_analysis.csv"
    results_df.to_csv(output_path, index=False)

    print("\nBootstrap iterations:", BOOTSTRAP_ITERATIONS)
    print("Saved:", output_path)
    print("\nPAIRED BOOTSTRAP ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_metrics(tp, fp, fn):
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return dice, iou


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

    # Collect GL ground-truth masks and predicted probabilities.
    gl_records = []
    sample_index = 0

    with torch.no_grad():
        for batch_index, (images, masks) in enumerate(loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)
            probabilities = torch.sigmoid(logits)

            probabilities = probabilities.cpu().numpy()
            masks = masks.cpu().numpy()

            for i in range(len(images)):
                class_name = classes[sample_index]

                if class_name == "gl":
                    gt = masks[i, 0] >= 0.5
                    prob = probabilities[i, 0]

                    gl_records.append({
                        "sample_index": sample_index,
                        "gt_area": int(gt.sum()),
                        "probability": prob,
                        "ground_truth": gt
                    })

                sample_index += 1

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Processed {batch_index + 1}/{len(loader)} batches"
                )

    if not gl_records:
        raise RuntimeError("No GL samples found in validation dataset.")

    # Create relative size groups using GL ground-truth areas.
    areas = np.array([record["gt_area"] for record in gl_records])

    q1, q2 = np.quantile(areas, [1/3, 2/3])

    print("\nGL TUMOR SIZE GROUPS")
    print("--------------------")
    print(f"Small:  GT area <= {q1:.0f} pixels")
    print(f"Medium: {q1:.0f} < GT area <= {q2:.0f} pixels")
    print(f"Large:  GT area > {q2:.0f} pixels")

    for record in gl_records:
        area = record["gt_area"]

        if area <= q1:
            record["size_group"] = "Small"
        elif area <= q2:
            record["size_group"] = "Medium"
        else:
            record["size_group"] = "Large"

    results = []

    for threshold in THRESHOLDS:
        for group in ["Small", "Medium", "Large"]:

            group_records = [
                r for r in gl_records
                if r["size_group"] == group
            ]

            image_dices = []
            image_ious = []

            total_tp = 0
            total_fp = 0
            total_fn = 0

            for record in group_records:
                gt = record["ground_truth"]
                pred = record["probability"] >= threshold

                tp = int(np.logical_and(pred, gt).sum())
                fp = int(np.logical_and(pred, ~gt).sum())
                fn = int(np.logical_and(~pred, gt).sum())

                dice, iou = calculate_metrics(tp, fp, fn)

                image_dices.append(dice)
                image_ious.append(iou)

                total_tp += tp
                total_fp += fp
                total_fn += fn

            pixel_dice, pixel_iou = calculate_metrics(
                total_tp, total_fp, total_fn
            )

            results.append({
                "threshold": threshold,
                "size_group": group,
                "samples": len(group_records),
                "min_gt_pixels": min(r["gt_area"] for r in group_records),
                "max_gt_pixels": max(r["gt_area"] for r in group_records),
                "mean_gt_pixels": np.mean(
                    [r["gt_area"] for r in group_records]
                ),
                "mean_dice": np.mean(image_dices),
                "mean_iou": np.mean(image_ious),
                "pixel_dice": pixel_dice,
                "pixel_iou": pixel_iou,
                "zero_dice_samples": sum(d == 0 for d in image_dices)
            })

    results_df = pd.DataFrame(results)

    print("\nGL TUMOR SIZE-WISE THRESHOLD RESULTS")
    print("=" * 105)
    print(results_df.round(4).to_string(index=False))

    output_path = OUTPUT_DIR / "gl_size_threshold_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\nSaved:", output_path)
    print("\nGL SIZE THRESHOLD ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

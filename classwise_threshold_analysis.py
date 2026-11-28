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


def main():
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

    all_probs = []
    all_masks = []

    with torch.no_grad():
        for i, (images, masks) in enumerate(loader):
            images = images.to(DEVICE)

            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.append(probs)
            all_masks.append(masks.numpy())

            if (i + 1) % 50 == 0:
                print(f"Processed {i + 1}/{len(loader)} batches")

    probabilities = np.concatenate(all_probs, axis=0)
    ground_truth = np.concatenate(all_masks, axis=0).astype(np.uint8)

    results = []

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(np.uint8)

        for class_name in ["gl", "me", "pi"]:
            indices = np.where(classes == class_name)[0]

            pred = predictions[indices]
            gt = ground_truth[indices]

            tp = np.logical_and(pred == 1, gt == 1).sum(axis=(1, 2, 3))
            fp = np.logical_and(pred == 1, gt == 0).sum(axis=(1, 2, 3))
            fn = np.logical_and(pred == 0, gt == 1).sum(axis=(1, 2, 3))

            dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
            iou = tp / (tp + fp + fn + 1e-8)

            total_tp = tp.sum()
            total_fp = fp.sum()
            total_fn = fn.sum()

            pixel_dice = (
                2 * total_tp /
                (2 * total_tp + total_fp + total_fn + 1e-8)
            )

            pixel_iou = (
                total_tp /
                (total_tp + total_fp + total_fn + 1e-8)
            )

            results.append({
                "threshold": threshold,
                "class": class_name.upper(),
                "samples": len(indices),
                "mean_dice": dice.mean(),
                "mean_iou": iou.mean(),
                "pixel_dice": pixel_dice,
                "pixel_iou": pixel_iou
            })

    result_df = pd.DataFrame(results)

    print("\nCLASS-WISE VALIDATION RESULTS")
    print("=" * 75)
    print(result_df.round(4).to_string(index=False))

    output_file = OUTPUT_DIR / "classwise_threshold_comparison.csv"
    result_df.to_csv(output_file, index=False)

    print("\nSaved:", output_file)
    print("\nCLASS-WISE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()

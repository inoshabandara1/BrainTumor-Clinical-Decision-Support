import sys
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
BRISC_DIR = ROOT / "ai-model" / "brisc"

sys.path.insert(0, str(BRISC_DIR))

from brisc_unet_model import BRISCUNet

IMAGE_SIZE = 256
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_CSV = ROOT / "ai-model" / "brisc_splits" / "test.csv"
ANALYSIS_CSV = ROOT / "ai-model" / "brisc" / "evaluation" / "gl_probability_analysis.csv"
CHECKPOINT_PATH = ROOT / "ai-model" / "brisc" / "outputs" / "best_brisc_unet.pth"

OUTPUT_DIR = ROOT / "ai-model" / "brisc" / "evaluation" / "small_tumor_failure_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class FailureDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]

        image_path = ROOT / row["image"]
        mask_path = ROOT / row["mask"]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        mask = mask.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask) >= 128).astype(np.uint8)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        return image_tensor, mask_array, row["image"]


def main():
    print("Device:", DEVICE)

    for path in [TEST_CSV, ANALYSIS_CSV, CHECKPOINT_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    evaluation = pd.read_csv(ANALYSIS_CSV)
    evaluation.columns = evaluation.columns.str.lower().str.strip()

    # Select 10 worst small GL cases using original analysis results.
    evaluation["gt_pixels"] = (
        evaluation["tp"] + evaluation["fn"]
    )

    small_cases = evaluation[
        (evaluation["class"].astype(str).str.lower() == "gl") &
        (evaluation["gt_pixels"] <= 658)
    ].sort_values("dice").head(10)

    print("\nSelected failure cases:", len(small_cases))

    test_records = pd.read_csv(TEST_CSV)

    test_records["image_name"] = test_records["image"].apply(
        lambda x: Path(x).name
    )

    selected = test_records[
        test_records["image_name"].isin(small_cases["image"])
    ].copy()

    if len(selected) != len(small_cases):
        missing = set(small_cases["image"]) - set(selected["image"])
        raise ValueError(f"Could not match these image paths: {missing}")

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

    dataset = FailureDataset(selected)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    results = []

    with torch.no_grad():
        for image_tensor, gt_mask, image_name in loader:
            image_tensor = image_tensor.to(DEVICE)

            logits = model(image_tensor)
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

            prediction = (probability >= THRESHOLD).astype(np.uint8)
            ground_truth = gt_mask[0].numpy().astype(np.uint8)

            tp = int(np.logical_and(prediction == 1, ground_truth == 1).sum())
            fp = int(np.logical_and(prediction == 1, ground_truth == 0).sum())
            fn = int(np.logical_and(prediction == 0, ground_truth == 1).sum())

            dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)

            image_name = image_name[0]
            original = image_tensor[0].cpu().numpy().transpose(1, 2, 0)

            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            axes[0].imshow(original)
            axes[0].set_title("Original MRI")

            axes[1].imshow(ground_truth, cmap="gray")
            axes[1].set_title("Ground Truth")

            axes[2].imshow(prediction, cmap="gray")
            axes[2].set_title("Prediction")

            axes[3].imshow(original)
            axes[3].imshow(
                ground_truth,
                cmap="Greens",
                alpha=0.45
            )
            axes[3].imshow(
                prediction,
                cmap="Reds",
                alpha=0.45
            )
            axes[3].set_title("GT (Green) / Pred (Red)")

            for ax in axes:
                ax.axis("off")

            fig.suptitle(
                f"{image_name}\nDice: {dice:.4f} | TP: {tp} | FP: {fp} | FN: {fn}"
            )

            plt.tight_layout()

            output_name = Path(image_name).stem + "_diagnostic.png"
            fig.savefig(OUTPUT_DIR / output_name, dpi=150, bbox_inches="tight")
            plt.close(fig)

            results.append({
                "image": image_name,
                "dice": dice,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "predicted_pixels": int(prediction.sum()),
                "ground_truth_pixels": int(ground_truth.sum())
            })

            print(f"Saved: {output_name} | Dice: {dice:.4f}")

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "visualization_metrics.csv",
        index=False
    )

    print("\nVISUALIZATION COMPLETED")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

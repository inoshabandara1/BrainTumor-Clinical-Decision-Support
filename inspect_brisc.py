from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

root = Path("brisc-dataset/brisc2025/segmentation_task")

samples = []

for split in ["train", "test"]:

    image_dir = root / split / "images"
    mask_dir = root / split / "masks"

    for image_file in sorted(image_dir.glob("*.jpg")):

        mask_file = mask_dir / (image_file.stem + ".png")

        if not mask_file.exists():
            continue

        image = np.array(Image.open(image_file).convert("RGB"))
        mask = np.array(Image.open(mask_file).convert("L"))

        binary = mask >= 128
        percentage = np.mean(binary) * 100

        if 0 < percentage < 0.1:
            samples.append((image, binary, image_file.name))

fig, axes = plt.subplots(len(samples), 3, figsize=(12, 4 * len(samples)))

for row, (image, mask, name) in enumerate(samples):

    y, x = np.where(mask)

    margin = 25

    x1 = max(0, x.min() - margin)
    x2 = min(512, x.max() + margin + 1)
    y1 = max(0, y.min() - margin)
    y2 = min(512, y.max() + margin + 1)

    crop_image = image[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]

    axes[row, 0].imshow(image)
    axes[row, 0].set_title(name)

    axes[row, 1].imshow(crop_image)
    axes[row, 1].imshow(
        np.ma.masked_where(~crop_mask, crop_mask),
        cmap="Reds",
        alpha=0.6
    )
    axes[row, 1].set_title("Zoomed MRI + Mask")

    axes[row, 2].imshow(crop_mask, cmap="gray")
    axes[row, 2].set_title("Zoomed Binary Mask")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.show()
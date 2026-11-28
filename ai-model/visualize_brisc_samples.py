from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

base = Path("brisc-dataset/brisc2025/segmentation_task")

samples = [
    ("Glioma", "gl", 1),
    ("Meningioma", "me", 0),
    ("Pituitary", "pi", 0),
]

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for row, (class_name, code, index) in enumerate(samples):

    image_files = sorted(
        (base / "train/images").glob(f"*_{code}_*.jpg")
    )

    if len(image_files) <= index:
        print(f"Not enough images for {class_name}")
        continue

    image_path = image_files[index]
    mask_path = base / "train/masks" / (image_path.stem + ".png")

    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))

    binary_mask = mask >= 128

    overlay = image.copy()
    overlay[binary_mask] = (
        0.5 * image[binary_mask] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[row, 0].imshow(image)
    axes[row, 0].set_title(f"{class_name} - MRI")

    axes[row, 1].imshow(binary_mask, cmap="gray")
    axes[row, 1].set_title("Binary Mask")

    axes[row, 2].imshow(overlay)
    axes[row, 2].set_title("Tumor Overlay")

    print(f"Checked: {image_path.name}")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.savefig("ai-model/brisc_three_samples.png", dpi=150)

print("\nSaved: ai-model/brisc_three_samples.png")

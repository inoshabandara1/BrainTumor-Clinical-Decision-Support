from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

base = Path("brisc-dataset/brisc2025/segmentation_task")

image_path = base / "train/images/brisc2025_train_00001_gl_ax_t1.jpg"
mask_path = base / "train/masks/brisc2025_train_00001_gl_ax_t1.png"

image = np.array(Image.open(image_path).convert("RGB"))
mask = np.array(Image.open(mask_path).convert("L"))

binary_mask = mask >= 128

overlay = image.copy()
overlay[binary_mask] = (
    0.5 * image[binary_mask] + 0.5 * np.array([255, 0, 0])
).astype(np.uint8)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image)
axes[0].set_title("Original MRI")

axes[1].imshow(binary_mask, cmap="gray")
axes[1].set_title("Binary Mask")

axes[2].imshow(overlay)
axes[2].set_title("MRI + Tumor Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("ai-model/brisc_mask_verification.png", dpi=150)

print("Saved: ai-model/brisc_mask_verification.png")

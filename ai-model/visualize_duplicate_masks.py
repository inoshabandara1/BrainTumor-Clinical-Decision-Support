import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

train = pd.read_csv("ai-model/brisc_splits/train.csv")
val = pd.read_csv("ai-model/brisc_splits/validation.csv")

pairs = [
    ("brisc2025_train_01276_me_ax_t1.jpg", "brisc2025_train_01277_me_ax_t1.jpg"),
    ("brisc2025_train_02100_me_sa_t1.jpg", "brisc2025_train_02099_me_sa_t1.jpg"),
    ("brisc2025_train_04596_pi_sa_t1.jpg", "brisc2025_train_04597_pi_sa_t1.jpg"),
    ("brisc2025_train_04677_pi_sa_t1.jpg", "brisc2025_train_04676_pi_sa_t1.jpg"),
    ("brisc2025_train_01667_me_co_t1.jpg", "brisc2025_train_01668_me_co_t1.jpg"),
]

fig, axes = plt.subplots(5, 3, figsize=(12, 18))

for i, (a, b) in enumerate(pairs):
    t = train[train["image"].str.endswith(a)].iloc[0]
    v = val[val["image"].str.endswith(b)].iloc[0]

    image = np.array(Image.open(t["image"]).convert("RGB"))
    mask1 = np.array(Image.open(t["mask"]).convert("L")) >= 128
    mask2 = np.array(Image.open(v["mask"]).convert("L")) >= 128

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Original MRI")

    axes[i, 1].imshow(mask1, cmap="gray")
    axes[i, 1].set_title("Training Mask")

    axes[i, 2].imshow(mask2, cmap="gray")
    axes[i, 2].set_title("Validation Mask")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()

output = "ai-model/brisc_unet_results/glioma_analysis/duplicate_mask_comparison.png"
plt.savefig(output, dpi=150, bbox_inches="tight")

print("Saved:", output)

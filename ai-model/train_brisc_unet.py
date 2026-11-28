import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

print("========== U-NET ENVIRONMENT CHECK ==========")

print("TensorFlow Version:", tf.__version__)
print("NumPy Version:", np.__version__)

print("\nGPU Devices:")
print(tf.config.list_physical_devices("GPU"))

dataset_path = Path(
    "brisc-dataset/brisc2025/segmentation_task"
)

print("\nDataset Path Exists:", dataset_path.exists())

for split in ["train", "test"]:

    image_dir = dataset_path / split / "images"
    mask_dir = dataset_path / split / "masks"

    print(f"\n{split.upper()}")

    print("Images:", len(list(image_dir.glob("*.jpg"))))
    print("Masks:", len(list(mask_dir.glob("*.png"))))

print("\n========== CHECK COMPLETED ==========")
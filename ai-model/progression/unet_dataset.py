from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class BraTSDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)

        self.cases = sorted([
            p for p in self.root_dir.iterdir()
            if p.is_dir()
        ])

        if len(self.cases) == 0:
            raise ValueError("No BraTS cases found.")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        case_dir = self.cases[index]
        case_id = case_dir.name

        t2f_path = case_dir / f"{case_id}-t2f.nii.gz"
        seg_path = case_dir / f"{case_id}-seg.nii.gz"

        image = nib.load(t2f_path).get_fdata().astype(np.float32)
        mask = nib.load(seg_path).get_fdata().astype(np.int64)

        # Normalize MRI intensity
        image = (image - image.mean()) / (image.std() + 1e-8)

        # Convert tumor labels to binary mask
        mask = (mask > 0).astype(np.float32)

        image = torch.from_numpy(image)
        mask = torch.from_numpy(mask)

        return image, mask, case_id


if __name__ == "__main__":

    DATASET_PATH = (
        "/mnt/c/BrainTumorProject/"
        "segmentation-dataset/"
        "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
    )

    dataset = BraTSDataset(DATASET_PATH)

    print("Number of cases:", len(dataset))

    image, mask, case_id = dataset[0]

    print("Case ID:", case_id)
    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Image dtype:", image.dtype)
    print("Mask dtype:", mask.dtype)
    print("Tumor voxels:", int(mask.sum()))
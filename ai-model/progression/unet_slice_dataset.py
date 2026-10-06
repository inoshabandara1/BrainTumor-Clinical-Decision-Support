from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class BraTSSliceDataset(Dataset):

    def __init__(
        self,
        root_dir,
        tumor_only=True,
        selected_cases=None,
        cache_size=5
    ):

        self.root_dir = Path(root_dir)
        self.tumor_only = tumor_only
        self.cache_size = cache_size

        # ----------------------------------------------------
        # Find all cases
        # ----------------------------------------------------

        all_cases = sorted([
            p
            for p in self.root_dir.iterdir()
            if p.is_dir()
        ])

        if selected_cases is not None:

            selected_names = {
                case.name
                for case in selected_cases
            }

            self.cases = [
                case
                for case in all_cases
                if case.name in selected_names
            ]

        else:

            self.cases = all_cases

        if len(self.cases) == 0:

            raise ValueError(
                "No BraTS cases found."
            )

        # ----------------------------------------------------
        # Case lookup
        # ----------------------------------------------------

        self.case_lookup = {
            case.name: case
            for case in self.cases
        }

        # ----------------------------------------------------
        # Cache
        #
        # Only a small number of cases are kept in RAM.
        # ----------------------------------------------------

        self.cache = {}

        # ----------------------------------------------------
        # Slice index
        #
        # We scan the segmentation masks only.
        # MRI volumes are NOT kept in memory.
        # ----------------------------------------------------

        self.slice_index = []

        print(
            f"Preparing {len(self.cases)} cases..."
        )

        for case_number, case_dir in enumerate(
            self.cases,
            start=1
        ):

            case_id = case_dir.name

            seg_path = (
                case_dir /
                f"{case_id}-seg.nii.gz"
            )

            # -----------------------------------------------
            # Load segmentation temporarily
            # -----------------------------------------------

            mask = nib.load(
                seg_path
            ).get_fdata()

            # Binary tumor mask
            mask = (
                mask > 0
            )

            # -----------------------------------------------
            # Find usable slices
            # -----------------------------------------------

            for z in range(
                mask.shape[2]
            ):

                if self.tumor_only:

                    tumor_pixels = np.sum(
                        mask[:, :, z]
                    )

                    if tumor_pixels > 0:

                        self.slice_index.append(
                            (
                                case_id,
                                z
                            )
                        )

                else:

                    self.slice_index.append(
                        (
                            case_id,
                            z
                        )
                    )

            # -----------------------------------------------
            # Delete temporary mask
            # -----------------------------------------------

            del mask

            # -----------------------------------------------
            # Progress
            # -----------------------------------------------

            if (
                case_number % 10 == 0
                or case_number == len(self.cases)
            ):

                print(
                    f"Prepared "
                    f"{case_number}/"
                    f"{len(self.cases)} cases"
                )

        print(
            "Total usable slices:",
            len(self.slice_index)
        )

    # ========================================================
    # Load one case
    # ========================================================

    def _load_case(
        self,
        case_id
    ):

        # ----------------------------------------------------
        # Return cached case if available
        # ----------------------------------------------------

        if case_id in self.cache:

            return self.cache[
                case_id
            ]

        case_dir = self.case_lookup[
            case_id
        ]

        t2f_path = (
            case_dir /
            f"{case_id}-t2f.nii.gz"
        )

        seg_path = (
            case_dir /
            f"{case_id}-seg.nii.gz"
        )

        # ----------------------------------------------------
        # Load T2-FLAIR
        # ----------------------------------------------------

        image = nib.load(
            t2f_path
        ).get_fdata().astype(
            np.float32
        )

        # ----------------------------------------------------
        # Load segmentation
        # ----------------------------------------------------

        mask = nib.load(
            seg_path
        ).get_fdata().astype(
            np.float32
        )

        # ----------------------------------------------------
        # Normalize MRI
        # ----------------------------------------------------

        mean = image.mean()

        std = image.std()

        image = (
            image - mean
        ) / (
            std + 1e-8
        )

        # ----------------------------------------------------
        # Binary tumor mask
        # ----------------------------------------------------

        mask = (
            mask > 0
        ).astype(
            np.float32
        )

        # ----------------------------------------------------
        # Add to cache
        # ----------------------------------------------------

        self.cache[
            case_id
        ] = (
            image,
            mask
        )

        # ----------------------------------------------------
        # Limit cache size
        # ----------------------------------------------------

        if len(self.cache) > self.cache_size:

            oldest_case = next(
                iter(self.cache)
            )

            if oldest_case != case_id:

                del self.cache[
                    oldest_case
                ]

        return (
            image,
            mask
        )

    # ========================================================
    # Dataset length
    # ========================================================

    def __len__(self):

        return len(
            self.slice_index
        )

    # ========================================================
    # Get slice
    # ========================================================

    def __getitem__(
        self,
        index
    ):

        case_id, z = (
            self.slice_index[index]
        )

        # ----------------------------------------------------
        # Load case
        # ----------------------------------------------------

        image, mask = self._load_case(
            case_id
        )

        # ----------------------------------------------------
        # Extract 2D slice
        # ----------------------------------------------------

        image_slice = (
            image[:, :, z]
        )

        mask_slice = (
            mask[:, :, z]
        )

        # ----------------------------------------------------
        # Convert to tensors
        # ----------------------------------------------------

        image_tensor = torch.from_numpy(
            image_slice.copy()
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask_slice.copy()
        ).unsqueeze(0)

        # ----------------------------------------------------
        # Resize image
        # ----------------------------------------------------

        image_tensor = F.interpolate(
            image_tensor.unsqueeze(0),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        ).squeeze(0)

        # ----------------------------------------------------
        # Resize mask
        # ----------------------------------------------------

        mask_tensor = F.interpolate(
            mask_tensor.unsqueeze(0),
            size=(224, 224),
            mode="nearest"
        ).squeeze(0)

        return (
            image_tensor,
            mask_tensor,
            case_id,
            z
        )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    DATASET_PATH = (
        "/mnt/c/BrainTumorProject/"
        "segmentation-dataset/"
        "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
    )

    # --------------------------------------------------------
    # Select only 10 cases for testing
    # --------------------------------------------------------

    all_cases = sorted([
        p
        for p in Path(DATASET_PATH).iterdir()
        if p.is_dir()
    ])

    test_cases = all_cases[:10]

    print()
    print(
        f"Testing with "
        f"{len(test_cases)} cases..."
    )

    # --------------------------------------------------------
    # Create dataset
    # --------------------------------------------------------

    dataset = BraTSSliceDataset(
        DATASET_PATH,
        tumor_only=True,
        selected_cases=test_cases,
        cache_size=2
    )

    print()

    print(
        "Dataset length:",
        len(dataset)
    )

    # --------------------------------------------------------
    # Test first sample
    # --------------------------------------------------------

    image, mask, case_id, z = dataset[0]

    print(
        "Case ID:",
        case_id
    )

    print(
        "Slice:",
        z
    )

    print(
        "Image shape:",
        image.shape
    )

    print(
        "Mask shape:",
        mask.shape
    )

    print(
        "Image dtype:",
        image.dtype
    )

    print(
        "Mask dtype:",
        mask.dtype
    )

    print(
        "Tumor pixels:",
        int(mask.sum())
    )
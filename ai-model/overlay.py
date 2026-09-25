import cv2
import numpy as np


# ------------------------------------------
# File paths
# ------------------------------------------

image_path = (
    r"C:\BrainTumorProject\dataset"
    r"\Brain Tumor MRI Dataset\Testing"
    r"\glioma\Te-gl_1.jpg"
)

mask_path = (
    r"C:\BrainTumorProject\ai-model"
    r"\tumor_mask.jpg"
)

output_path = (
    r"C:\BrainTumorProject\ai-model"
    r"\tumor_overlay.jpg"
)


# ------------------------------------------
# Load original MRI
# ------------------------------------------

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        "Original MRI image could not be loaded."
    )


# ------------------------------------------
# Load tumor candidate mask
# ------------------------------------------

mask = cv2.imread(
    mask_path,
    cv2.IMREAD_GRAYSCALE
)

if mask is None:
    raise FileNotFoundError(
        "Tumor mask could not be loaded."
    )


# ------------------------------------------
# Make sure mask size matches MRI
# ------------------------------------------

if mask.shape[:2] != image.shape[:2]:

    mask = cv2.resize(
        mask,
        (
            image.shape[1],
            image.shape[0]
        ),
        interpolation=cv2.INTER_NEAREST
    )


# ------------------------------------------
# Create colored mask
# ------------------------------------------

colored_mask = np.zeros_like(
    image
)

colored_mask[:, :, 2] = mask


# ------------------------------------------
# Create overlay
# ------------------------------------------

overlay = cv2.addWeighted(
    image,
    0.70,
    colored_mask,
    0.30,
    0
)


# ------------------------------------------
# Save overlay
# ------------------------------------------

cv2.imwrite(
    output_path,
    overlay
)


print("Tumor overlay created successfully.")

print(
    f"Output saved to: {output_path}"
)
import cv2
import numpy as np


def create_brain_roi(image):
    """
    Create an approximate brain region of interest.

    This is a prototype method and is not a
    clinically validated skull-stripping method.
    """

    height, width = image.shape[:2]

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    center = (
        width // 2,
        height // 2
    )

    axes = (
        int(width * 0.40),
        int(height * 0.43)
    )

    cv2.ellipse(
        mask,
        center,
        axes,
        0,
        0,
        360,
        255,
        -1
    )

    return mask


def detect_tumor_candidate(image_path, output_path):

    # ------------------------------------------
    # 1. Load image
    # ------------------------------------------

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    # ------------------------------------------
    # 2. Grayscale
    # ------------------------------------------

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # ------------------------------------------
    # 3. Blur
    # ------------------------------------------

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # ------------------------------------------
    # 4. Brain ROI
    # ------------------------------------------

    brain_mask = create_brain_roi(
        blurred
    )

    brain_region = cv2.bitwise_and(
        blurred,
        blurred,
        mask=brain_mask
    )

    # ------------------------------------------
    # 5. Bright candidate detection
    # ------------------------------------------

    _, tumor_mask = cv2.threshold(
        brain_region,
        150,
        255,
        cv2.THRESH_BINARY
    )

    # ------------------------------------------
    # 6. Morphological processing
    # ------------------------------------------

    kernel = np.ones(
        (7, 7),
        np.uint8
    )

    tumor_mask = cv2.morphologyEx(
        tumor_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    tumor_mask = cv2.morphologyEx(
        tumor_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # ------------------------------------------
    # 7. Find contours
    # ------------------------------------------

    contours, _ = cv2.findContours(
        tumor_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = gray.shape

    center_x = width / 2
    center_y = height / 2

    # New combined candidate mask
    candidate_mask = np.zeros_like(
        tumor_mask
    )

    selected_contours = []

    # ------------------------------------------
    # 8. Select multiple central candidates
    # ------------------------------------------

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area < 80:
            continue

        x, y, w, h = cv2.boundingRect(
            contour
        )

        contour_center_x = x + (w / 2)
        contour_center_y = y + (h / 2)

        distance = np.sqrt(
            (contour_center_x - center_x) ** 2
            +
            (contour_center_y - center_y) ** 2
        )

        # Ignore candidates far from the brain centre
        if distance > 130:
            continue

        # Keep reasonably sized central regions
        if area > 80:
            selected_contours.append(
                contour
            )

    # ------------------------------------------
    # 9. Combine selected contours
    # ------------------------------------------

    if selected_contours:

        cv2.drawContours(
            candidate_mask,
            selected_contours,
            -1,
            255,
            -1
        )

        # Clean combined mask
        combine_kernel = np.ones(
            (9, 9),
            np.uint8
        )

        candidate_mask = cv2.morphologyEx(
            candidate_mask,
            cv2.MORPH_CLOSE,
            combine_kernel
        )

        # --------------------------------------
        # 10. Find final combined contour
        # --------------------------------------

        final_contours, _ = cv2.findContours(
            candidate_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if final_contours:

            best_contour = max(
                final_contours,
                key=cv2.contourArea
            )

            area = cv2.contourArea(
                best_contour
            )

            x, y, w, h = cv2.boundingRect(
                best_contour
            )

            # ----------------------------------
            # 11. Draw final candidate
            # ----------------------------------

            result = image.copy()

            cv2.drawContours(
                result,
                [best_contour],
                -1,
                (0, 0, 255),
                2
            )

            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

            print(
                "\n===== COMBINED TUMOR CANDIDATE ====="
            )

            print(
                f"Area: {area:.2f} pixels"
            )

            print(
                f"Width: {w} pixels"
            )

            print(
                f"Height: {h} pixels"
            )

            print(
                f"Bounding Box: "
                f"X={x}, Y={y}, "
                f"W={w}, H={h}"
            )

        else:

            result = image.copy()

            print(
                "Could not create final contour."
            )

    else:

        result = image.copy()

        print(
            "No suitable central candidate detected."
        )

    # ------------------------------------------
    # 12. Save mask
    # ------------------------------------------

    mask_path = (
        r"C:\BrainTumorProject\ai-model"
        r"\tumor_mask.jpg"
    )

    cv2.imwrite(
        mask_path,
        candidate_mask
    )

    # ------------------------------------------
    # 13. Save result
    # ------------------------------------------

    cv2.imwrite(
        output_path,
        result
    )

    print(
        f"\nTumor mask saved to:"
        f"\n{mask_path}"
    )

    print(
        f"\nSegmentation result saved to:"
        f"\n{output_path}"
    )


if __name__ == "__main__":

    image_path = (
        r"C:\BrainTumorProject\dataset"
        r"\Brain Tumor MRI Dataset\Testing"
        r"\glioma\Te-gl_1.jpg"
    )

    output_path = (
        r"C:\BrainTumorProject\ai-model"
        r"\segmentation_result.jpg"
    )

    detect_tumor_candidate(
        image_path,
        output_path
    )
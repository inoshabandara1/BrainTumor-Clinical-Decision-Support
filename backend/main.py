
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
import io
import os
import gzip
import tempfile
import math

from pathlib import Path

import numpy as np
import tensorflow as tf
import nibabel as nib

from PIL import Image


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

AI_MODEL_DIR = PROJECT_DIR / "ai-model"

MODEL_PATH = (
    AI_MODEL_DIR
    / "brain_tumor_efficientnetb0_v4_focal.keras"
)


# ============================================================
# ADD AI-MODEL DIRECTORY TO PYTHON PATH
# ============================================================

sys.path.append(str(AI_MODEL_DIR))


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

from progression.progression_engine import (
    analyze_progression
)

from progression.tumor_volume_predictor import (
    predict_tumor_volume
)

from backend.decision_support import (
    generate_decision_support,
    generate_progression_decision_support
)


# ============================================================
# LOAD V4 BRAIN TUMOR MODEL
# ============================================================

print("\n===== LOADING V4 BRAIN TUMOR MODEL =====")

try:

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("V4 model loaded successfully!")

except Exception as e:

    print("ERROR: Could not load V4 model.")
    print(e)

    model = None


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# ============================================================
# IMAGE CONFIGURATION
# ============================================================

IMAGE_SIZE = (224, 224)


# ============================================================
# CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="🧠 Brain Tumor Clinical Decision Support API",
    description="""
## AI-Powered Brain MRI Analysis & Clinical Decision Support

AI-assisted brain MRI classification and progression analysis system.

### Core Capabilities

- MRI Classification
- Tumor Segmentation
- Tumor Progression Analysis
- Tumor Volume Estimation
- Clinical Decision Support

### Supported Tumor Classes

`Glioma` • `Meningioma` • `Pituitary` • `No Tumor`

### AI Models

- EfficientNetB0 V4 — MRI classification
- U-Net — Tumor segmentation and volume estimation

> ⚠️ Clinical Disclaimer: This system is intended for research
> and clinical decision-support purposes only. It must not be used
> as a standalone diagnostic system.
""",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PROGRESSION REQUEST MODEL
# ============================================================

class ProgressionRequest(BaseModel):

    baseline: float
    followup: float


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "Brain Tumor Clinical Decision Support API",
        "status": "running"
    }


# ============================================================
# AI PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    tags=["🧠 MRI Classification"],
    summary="Classify Brain MRI",
    description="""
Upload a brain MRI image and classify it into one of four classes:

- Glioma
- Meningioma
- Pituitary
- No Tumor

The endpoint also returns prediction confidence, class probabilities,
clinical decision-support information, and a safety disclaimer.
"""
)
async def predict(
    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # CHECK MODEL
    # --------------------------------------------------------

    if model is None:

        raise HTTPException(
            status_code=500,
            detail="Brain tumor model is not loaded."
        )

    # --------------------------------------------------------
    # CHECK IMAGE FILE EXTENSION
    # --------------------------------------------------------

    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    }

    file_extension = Path(
        file.filename or ""
    ).suffix.lower()

    if file_extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid MRI image file."
        )

    try:

        # ----------------------------------------------------
        # READ UPLOADED IMAGE
        # ----------------------------------------------------

        image_bytes = await file.read()

        if not image_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded image file is empty."
            )

        # ----------------------------------------------------
        # VALIDATE IMAGE
        # ----------------------------------------------------

        try:

            image = Image.open(
                io.BytesIO(image_bytes)
            )

            image.verify()

            image = Image.open(
                io.BytesIO(image_bytes)
            )

        except Exception:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid image."
            )

        # ----------------------------------------------------
        # CONVERT IMAGE TO RGB
        # ----------------------------------------------------

        image = image.convert("RGB")

        # ----------------------------------------------------
        # RESIZE IMAGE
        # ----------------------------------------------------

        image = image.resize(
            IMAGE_SIZE
        )

        # ----------------------------------------------------
        # CONVERT IMAGE TO NUMPY ARRAY
        # ----------------------------------------------------

        image_array = np.array(
            image,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # ADD BATCH DIMENSION
        # ----------------------------------------------------

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        # ----------------------------------------------------
        # FIND PREDICTED CLASS
        # ----------------------------------------------------

        predicted_index = int(
            np.argmax(predictions)
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        # ----------------------------------------------------
        # CALCULATE CONFIDENCE
        # ----------------------------------------------------

        confidence = (
            float(predictions[predicted_index])
            * 100
        )

        # ----------------------------------------------------
        # CALCULATE CLASS PROBABILITIES
        # ----------------------------------------------------

        probabilities = {

            CLASS_NAMES[i]:
            round(
                float(predictions[i]) * 100,
                2
            )

            for i in range(
                len(CLASS_NAMES)
            )
        }

        # ----------------------------------------------------
        # GENERATE DECISION SUPPORT
        # ----------------------------------------------------

        decision_support = generate_decision_support(
            predicted_class=predicted_class,
            confidence=confidence
        )

        # ----------------------------------------------------
        # RETURN COMPLETE RESPONSE
        # ----------------------------------------------------

        return {

            "filename": file.filename,

            "predicted_class": predicted_class,

            "confidence": round(
                confidence,
                2
            ),

            "probabilities": probabilities,

            "clinical_message": decision_support[
                "clinical_message"
            ],

            "disclaimer": decision_support[
                "disclaimer"
            ]
        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ============================================================
# PROGRESSION ANALYSIS ENDPOINT
# ============================================================

@app.post(
    "/progression",
    tags=["📊 Progression Analysis"],
    summary="Analyze Tumor Progression",
    description="""
Analyze tumor progression using baseline and follow-up tumor volumes.

The endpoint calculates the percentage change and assigns a progression
category such as Stable Disease, Progressive Disease, or Positive Response.
"""
)
def progression(
    request: ProgressionRequest
):

    try:

        # ----------------------------------------------------
        # VALIDATE FINITE NUMERIC VALUES
        # Reject NaN, Infinity and -Infinity
        # ----------------------------------------------------

        if not math.isfinite(request.baseline):

            raise HTTPException(
                status_code=400,
                detail="Baseline value must be a finite number."
            )

        if not math.isfinite(request.followup):

            raise HTTPException(
                status_code=400,
                detail="Follow-up value must be a finite number."
            )

        # ----------------------------------------------------
        # ANALYZE PROGRESSION
        # ----------------------------------------------------

        result = analyze_progression(
            baseline=request.baseline,
            followup=request.followup
        )

        # ----------------------------------------------------
        # GENERATE DECISION SUPPORT
        # ----------------------------------------------------

        decision_support = generate_progression_decision_support(
            progression_status=result["status"],
            percentage_change=result["percentage_change"]
        )

        # ----------------------------------------------------
        # ADD CLINICAL MESSAGE
        # ----------------------------------------------------

        result["clinical_message"] = decision_support[
            "clinical_message"
        ]

        # ----------------------------------------------------
        # ADD DISCLAIMER
        # ----------------------------------------------------

        result["disclaimer"] = decision_support[
            "disclaimer"
        ]

        # ----------------------------------------------------
        # RETURN COMPLETE RESULT
        # ----------------------------------------------------

        return result

    except HTTPException:

        # Preserve intentional HTTP errors
        raise

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Progression analysis failed: {str(e)}"
        )

# ============================================================
# HELPER FUNCTION - VALIDATE MRI FILE
# ============================================================

def validate_mri_file(
    file_content: bytes,
    filename: str,
    file_label: str
):

    # --------------------------------------------------------
    # CHECK EMPTY FILE
    # --------------------------------------------------------

    if not file_content:

        raise HTTPException(
            status_code=400,
            detail=f"{file_label} MRI file is empty."
        )

    filename_lower = filename.lower()

    # --------------------------------------------------------
    # CHECK GZIP SIGNATURE AND INTEGRITY
    # --------------------------------------------------------

    if filename_lower.endswith(".nii.gz"):

        if not file_content.startswith(b"\x1f\x8b"):

            raise HTTPException(
                status_code=400,
                detail=(
                    f"{file_label} file is not a valid "
                    "gzip-compressed NIfTI file."
                )
            )

        try:

            gzip.decompress(file_content)

        except (
            gzip.BadGzipFile,
            EOFError,
            OSError
        ):

            raise HTTPException(
                status_code=400,
                detail=(
                    f"{file_label} MRI file contains "
                    "corrupted gzip data."
                )
            )

    # --------------------------------------------------------
    # CREATE TEMPORARY FILE FOR NIFTI VALIDATION
    # --------------------------------------------------------

    suffix = (
        ".nii.gz"
        if filename_lower.endswith(".nii.gz")
        else ".nii"
    )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(file_content)

            temp_path = temp_file.name

        # ----------------------------------------------------
        # LOAD ACTUAL NIFTI IMAGE
        # ----------------------------------------------------

        try:

            nii_image = nib.load(
                temp_path
            )

            # Check that the image is 3D
            if len(nii_image.shape) != 3:

                raise ValueError(
                    "MRI image must be a 3D volume."
                )

            # Check dimensions
            if any(
                dimension <= 0
                for dimension in nii_image.shape
            ):

                raise ValueError(
                    "MRI image has invalid dimensions."
                )

            # Check affine matrix
            if not np.all(
                np.isfinite(nii_image.affine)
            ):

                raise ValueError(
                    "MRI image has an invalid affine matrix."
                )

        except Exception as e:

            raise HTTPException(
                status_code=400,
                detail=(
                    f"{file_label} file is not a valid "
                    f"NIfTI MRI file: {str(e)}"
                )
            )

    finally:

        # ----------------------------------------------------
        # DELETE VALIDATION TEMPORARY FILE
        # ----------------------------------------------------

        if (
            temp_path is not None
            and os.path.exists(temp_path)
        ):

            os.remove(temp_path)


# ============================================================
# AUTOMATIC MRI PROGRESSION ENDPOINT
# ============================================================

@app.post(
    "/progression/mri",
    tags=["📊 Progression Analysis"],
    summary="Analyze Progression from MRI Files",
    description="""
Upload baseline and follow-up MRI NIfTI files (.nii or .nii.gz).

The system uses the U-Net segmentation model to:

1. Segment the tumor region
2. Estimate tumor volume
3. Compare baseline and follow-up volumes
4. Calculate percentage change
5. Determine progression status
6. Generate clinical decision-support information

This endpoint is intended for research and decision-support purposes.
"""
)
async def progression_from_mri(
    baseline_file: UploadFile = File(...),
    followup_file: UploadFile = File(...)
):

    baseline_temp = None
    followup_temp = None

    try:

        # ----------------------------------------------------
        # CHECK FILE EXTENSIONS
        # ----------------------------------------------------

        baseline_name = (
            baseline_file.filename or ""
        )

        followup_name = (
            followup_file.filename or ""
        )

        if not (
            baseline_name.lower().endswith(".nii.gz")
            or baseline_name.lower().endswith(".nii")
        ):

            raise HTTPException(
                status_code=400,
                detail=(
                    "Baseline file must be a "
                    "NIfTI MRI file (.nii or .nii.gz)."
                )
            )

        if not (
            followup_name.lower().endswith(".nii.gz")
            or followup_name.lower().endswith(".nii")
        ):

            raise HTTPException(
                status_code=400,
                detail=(
                    "Follow-up file must be a "
                    "NIfTI MRI file (.nii or .nii.gz)."
                )
            )

        # ----------------------------------------------------
        # READ UPLOADED FILES
        # ----------------------------------------------------

        baseline_content = await baseline_file.read()

        followup_content = await followup_file.read()

        # ----------------------------------------------------
        # VALIDATE BASELINE MRI
        # ----------------------------------------------------

        validate_mri_file(
            file_content=baseline_content,
            filename=baseline_name,
            file_label="Baseline"
        )

        # ----------------------------------------------------
        # VALIDATE FOLLOW-UP MRI
        # ----------------------------------------------------

        validate_mri_file(
            file_content=followup_content,
            filename=followup_name,
            file_label="Follow-up"
        )

        # ----------------------------------------------------
        # DETERMINE FILE EXTENSIONS
        # ----------------------------------------------------

        baseline_suffix = (
            ".nii.gz"
            if baseline_name.lower().endswith(".nii.gz")
            else ".nii"
        )

        followup_suffix = (
            ".nii.gz"
            if followup_name.lower().endswith(".nii.gz")
            else ".nii"
        )

        # ----------------------------------------------------
        # CREATE TEMPORARY FILES
        # ----------------------------------------------------

        baseline_temp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=baseline_suffix
        )

        followup_temp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=followup_suffix
        )

        # ----------------------------------------------------
        # SAVE UPLOADED MRI FILES
        # ----------------------------------------------------

        baseline_temp.write(
            baseline_content
        )

        followup_temp.write(
            followup_content
        )

        baseline_temp.close()

        followup_temp.close()

        # ----------------------------------------------------
        # PREDICT BASELINE TUMOR VOLUME
        # ----------------------------------------------------

        baseline_result = predict_tumor_volume(
            baseline_temp.name
        )

        # ----------------------------------------------------
        # PREDICT FOLLOW-UP TUMOR VOLUME
        # ----------------------------------------------------

        followup_result = predict_tumor_volume(
            followup_temp.name
        )

        # ----------------------------------------------------
        # EXTRACT TUMOR VOLUMES
        # ----------------------------------------------------

        baseline_volume = baseline_result[
            "tumor_volume_ml"
        ]

        followup_volume = followup_result[
            "tumor_volume_ml"
        ]

        # ----------------------------------------------------
        # PROGRESSION ANALYSIS
        # ----------------------------------------------------

        progression_result = analyze_progression(
            baseline=baseline_volume,
            followup=followup_volume
        )

        # ----------------------------------------------------
        # GENERATE DECISION SUPPORT
        # ----------------------------------------------------

        decision_support = generate_progression_decision_support(
            progression_status=progression_result["status"],
            percentage_change=progression_result[
                "percentage_change"
            ]
        )

        # ----------------------------------------------------
        # RETURN COMPLETE RESULT
        # ----------------------------------------------------

        return {

            "baseline_file": baseline_name,

            "followup_file": followup_name,

            "baseline_volume_ml": baseline_volume,

            "followup_volume_ml": followup_volume,

            "percentage_change": progression_result[
                "percentage_change"
            ],

            "progression_status": progression_result[
                "status"
            ],

            "clinical_message": decision_support[
                "clinical_message"
            ],

            "disclaimer": decision_support[
                "disclaimer"
            ]
        }

    except HTTPException:

        raise

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=(
                "Automatic MRI progression "
                f"analysis failed: {str(e)}"
            )
        )

    finally:

        # ----------------------------------------------------
        # CLOSE TEMPORARY FILES
        # ----------------------------------------------------

        if (
            baseline_temp is not None
            and not baseline_temp.closed
        ):

            baseline_temp.close()

        if (
            followup_temp is not None
            and not followup_temp.closed
        ):

            followup_temp.close()

        # ----------------------------------------------------
        # DELETE TEMPORARY FILES
        # ----------------------------------------------------

        if (
            baseline_temp is not None
            and os.path.exists(baseline_temp.name)
        ):

            os.remove(
                baseline_temp.name
            )

        if (
            followup_temp is not None
            and os.path.exists(followup_temp.name)
        ):

            os.remove(
                followup_temp.name
            )

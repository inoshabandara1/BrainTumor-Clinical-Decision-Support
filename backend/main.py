from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
from pathlib import Path
import io

import numpy as np
import tensorflow as tf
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
    title="Brain Tumor Clinical Decision Support API",
    description=(
        "AI-powered API for brain tumor MRI classification "
        "and progression analysis."
    ),
    version="1.0.0"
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

@app.post("/predict")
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
        # CHECK IMAGE FILE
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


        # ----------------------------------------------------
        # OPEN IMAGE
        # ----------------------------------------------------

        image = Image.open(
            io.BytesIO(image_bytes)
        )


        # ----------------------------------------------------
        # CONVERT IMAGE TO RGB
        # ----------------------------------------------------

        image = image.convert("RGB")


        # ----------------------------------------------------
        # RESIZE TO MODEL INPUT SIZE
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
        # CALCULATE ALL CLASS PROBABILITIES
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

            "filename":
                file.filename,

            "predicted_class":
                predicted_class,

            "confidence":
                round(
                    confidence,
                    2
                ),

            "probabilities":
                probabilities,

            "clinical_message":
                decision_support[
                    "clinical_message"
                ],

            "disclaimer":
                decision_support[
                    "disclaimer"
                ]
        }


    # --------------------------------------------------------
    # ERROR HANDLING
    # --------------------------------------------------------

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ============================================================
# PROGRESSION ANALYSIS ENDPOINT
# ============================================================

@app.post("/progression")
def progression(
    request: ProgressionRequest
):

    try:

        result = analyze_progression(
            baseline=request.baseline,
            followup=request.followup
        )

        decision_support = generate_progression_decision_support(
            progression_status=result["status"],
            percentage_change=result["percentage_change"]
        )

        result["clinical_message"] = decision_support["clinical_message"]
        result["disclaimer"] = decision_support["disclaimer"]

        return result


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
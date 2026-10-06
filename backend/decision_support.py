def generate_decision_support(predicted_class, confidence):
    """
    Generate informational clinical decision-support guidance
    based on the predicted tumor class.

    This output is supportive information only and does not
    replace assessment by a qualified medical professional.
    """

    if predicted_class == "glioma":

        message = (
            "The model classified the MRI as Glioma. "
            "Clinical and radiological review is required "
            "to confirm the finding and determine the "
            "appropriate next steps."
        )

    elif predicted_class == "meningioma":

        message = (
            "The model classified the MRI as Meningioma. "
            "Clinical and radiological review is required "
            "to confirm the finding and determine the "
            "appropriate next steps."
        )

    elif predicted_class == "pituitary":

        message = (
            "The model classified the MRI as Pituitary tumor. "
            "Clinical and radiological review is required "
            "to confirm the finding and determine the "
            "appropriate next steps."
        )

    elif predicted_class == "notumor":

        message = (
            "The model did not detect a tumor class in this MRI. "
            "The result should still be reviewed together with "
            "the patient's clinical information and the original "
            "MRI by a qualified medical professional."
        )

    else:

        message = (
            "The prediction could not be classified. "
            "Professional clinical review is recommended."
        )

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "clinical_message": message,
        "disclaimer": (
            "This AI output is for decision-support purposes "
            "only and must not be used as a standalone diagnosis."
        )
    }


if __name__ == "__main__":

    print("\n===== DECISION SUPPORT TEST =====")

    result = generate_decision_support(
        predicted_class="glioma",
        confidence=93.42
    )

    print("Predicted Class:", result["predicted_class"])
    print("Confidence:", result["confidence"])
    print("Clinical Message:", result["clinical_message"])
    print("Disclaimer:", result["disclaimer"])
def generate_progression_decision_support(
    progression_status,
    percentage_change
):
    """
    Generate informational clinical decision-support guidance
    based on tumor progression status.

    This output is supportive information only and does not
    replace assessment by a qualified medical professional.
    """

    if progression_status == "Progressive Disease":

        message = (
            f"The analysis indicates a {percentage_change:.2f}% "
            "increase in tumor volume, classified as Progressive "
            "Disease. Clinical and radiological review is recommended "
            "to assess the finding and determine appropriate next steps."
        )

    elif progression_status == "Positive Response":

        message = (
            f"The analysis indicates a {abs(percentage_change):.2f}% "
            "reduction in tumor volume, classified as Positive Response. "
            "Clinical and radiological review is recommended to assess "
            "the treatment response."
        )

    elif progression_status == "Stable Disease":

        message = (
            f"The analysis indicates a {percentage_change:.2f}% change "
            "in tumor volume, classified as Stable Disease. Continued "
            "clinical and radiological follow-up should be considered."
        )

    else:

        message = (
            "The progression status could not be determined. "
            "Professional clinical review is recommended."
        )

    return {
        "progression_status": progression_status,
        "percentage_change": round(percentage_change, 2),
        "clinical_message": message,
        "disclaimer": (
            "This AI output is for decision-support purposes "
            "only and must not be used as a standalone diagnosis."
        )
    }

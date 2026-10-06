def analyze_progression(baseline_volume_ml, followup_volume_ml):
    """
    Compare baseline and follow-up tumor volumes
    and determine progression status.
    """

    if baseline_volume_ml <= 0:
        raise ValueError("Baseline volume must be greater than zero.")

    percentage_change = round(
        ((followup_volume_ml - baseline_volume_ml)
        / baseline_volume_ml) * 100,
        2
    )

    if percentage_change > 25:
        status = "Progressive Disease"
    elif percentage_change < -50:
        status = "Positive Response"
    else:
        status = "Stable Disease"

    return {
        "baseline_volume_ml": round(baseline_volume_ml, 2),
        "followup_volume_ml": round(followup_volume_ml, 2),
        "percentage_change": round(percentage_change, 2),
        "status": status
    }

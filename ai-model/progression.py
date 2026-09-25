def calculate_percentage_change(baseline_value, followup_value):
    """
    Calculate percentage change between baseline
    and follow-up measurements.
    """

    if baseline_value <= 0:
        raise ValueError("Baseline value must be greater than zero.")

    percentage_change = (
        (followup_value - baseline_value)
        / baseline_value
    ) * 100

    return percentage_change


def classify_progression(percentage_change):
    """
    Classify progression based on the proposed
    decision-support thresholds.
    """

    if percentage_change > 25:
        return "Progressive Disease"

    elif percentage_change < -50:
        return "Positive Response"

    else:
        return "Stable Disease"


def calculate_tumor_measurement(length, width):
    """
    Calculate a simple tumor measurement using
    length and width.
    """

    if length <= 0 or width <= 0:
        raise ValueError(
            "Length and width must be greater than zero."
        )

    measurement = length * width

    return measurement


if __name__ == "__main__":

    # ==========================================
    # BASIC PROGRESSION TEST
    # ==========================================

    baseline = 100
    followup = 130

    change = calculate_percentage_change(
        baseline,
        followup
    )

    result = classify_progression(change)

    print("===== BASIC PROGRESSION TEST =====")

    print(f"Baseline: {baseline}")
    print(f"Follow-up: {followup}")
    print(f"Percentage Change: {change:.2f}%")
    print(f"Progression Category: {result}")


    # ==========================================
    # TUMOR MEASUREMENT TEST
    # ==========================================

    baseline_length = 40
    baseline_width = 30

    followup_length = 50
    followup_width = 30

    baseline_measurement = calculate_tumor_measurement(
        baseline_length,
        baseline_width
    )

    followup_measurement = calculate_tumor_measurement(
        followup_length,
        followup_width
    )

    change = calculate_percentage_change(
        baseline_measurement,
        followup_measurement
    )

    result = classify_progression(change)

    print("\n===== TUMOR MEASUREMENT TEST =====")

    print(
        f"Baseline Length: "
        f"{baseline_length}"
    )

    print(
        f"Baseline Width: "
        f"{baseline_width}"
    )

    print(
        f"Baseline Measurement: "
        f"{baseline_measurement}"
    )

    print(
        f"Follow-up Length: "
        f"{followup_length}"
    )

    print(
        f"Follow-up Width: "
        f"{followup_width}"
    )

    print(
        f"Follow-up Measurement: "
        f"{followup_measurement}"
    )

    print(
        f"Percentage Change: "
        f"{change:.2f}%"
    )

    print(
        f"Progression Category: "
        f"{result}"
    )
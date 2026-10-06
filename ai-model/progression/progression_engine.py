def calculate_percentage_change(baseline, followup):
    """
    Calculate percentage change between baseline
    and follow-up measurements.
    """

    if baseline <= 0:
        raise ValueError(
            "Baseline value must be greater than zero."
        )

    if followup < 0:
        raise ValueError(
            "Follow-up value cannot be negative."
        )

    percentage_change = round(
        ((followup - baseline) / baseline) * 100,
        2
    )

    return percentage_change

def classify_progression(percentage_change):
    """
    Classify disease status according to
    the project progression rules.

    > 25%   -> Progressive Disease
    < -50%  -> Positive Response
    Else    -> Stable Disease
    """

    if percentage_change > 25:
        return "Progressive Disease"

    elif percentage_change < -50:
        return "Positive Response"

    else:
        return "Stable Disease"


def analyze_progression(baseline, followup):
    """
    Perform complete progression analysis.

    Returns a structured dictionary that can
    later be directly used by the FastAPI
    /progression endpoint.
    """

    percentage_change = calculate_percentage_change(
        baseline,
        followup
    )

    status = classify_progression(
        percentage_change
    )

    return {
        "baseline": baseline,
        "followup": followup,
        "percentage_change": round(
            percentage_change,
            2
        ),
        "status": status
    }


if __name__ == "__main__":

    print("\n===== PROGRESSION ENGINE TEST =====")

    result = analyze_progression(
        baseline=1200,
        followup=1500
    )

    print("Baseline:", result["baseline"])

    print("Follow-up:", result["followup"])

    print(
        "Percentage Change:",
        f'{result["percentage_change"]:.2f}%'
    )

    print("Status:", result["status"])
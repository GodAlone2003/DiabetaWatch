"""
Shared helpers for turning a model's predicted probability into the
Low / Medium / High risk label shown on the DiabetaWatch dashboard
and OLED (see Progress Report, Section 4.1).
"""

from __future__ import annotations


def probability_to_risk_band(probability: float) -> str:
    """
    Map a predicted probability of the positive class (0.0 - 1.0) to a
    Low / Medium / High risk band.

    Thresholds:
        < 0.33         -> Low
        0.33 - 0.66     -> Medium
        > 0.66          -> High

    These cut points are a reasonable starting default for a v1 prototype.
    They are NOT clinically validated -- once real wearable data is being
    collected, recalibrate against labelled outcomes (e.g. via
    sklearn.calibration or a precision/recall sweep per band).
    """
    if probability < 0.33:
        return "Low"
    elif probability < 0.66:
        return "Medium"
    else:
        return "High"


def risk_result(probability: float) -> dict:
    """Build the JSON-friendly result the /predict endpoint returns."""
    return {
        "probability": round(float(probability), 4),
        "risk_level": probability_to_risk_band(probability),
    }

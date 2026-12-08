"""
predict.py
-----------
Loads the saved model bundle (model + encoders + feature order)
and provides a simple function to predict risk for one new patient.
"""

import math
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "stroke_model.joblib"

_bundle = None


def _get_bundle():
    global _bundle

    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)

    return _bundle


def predict_risk(patient: dict) -> float:
    """
    patient: dictionary containing raw patient feature values.

    Returns:
        Stroke risk probability between 0 and 1.
    """

    bundle = _get_bundle()

    model = bundle["model"]
    encoders = bundle["encoders"]
    feature_order = bundle["feature_order"]

    row = patient.copy()

    for col, le in encoders.items():
        if col in row:
            row[col] = le.transform([row[col]])[0]

    X = pd.DataFrame(
        [[row[feat] for feat in feature_order]],
        columns=feature_order
    )

    proba = float(model.predict_proba(X)[0][1])
    if not math.isfinite(proba) or not 0.0 <= proba <= 1.0:
        raise ValueError("Model returned a score outside the finite [0, 1] range.")

    return proba


if __name__ == "__main__":

    example_patient = {
        "gender": "Male",
        "age": 67,
        "hypertension": 0,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 228.69,
        "bmi": 36.6,
        "smoking_status": "formerly smoked",
    }

    risk = predict_risk(example_patient)

    print("Predicted stroke risk:", risk)
    print("Predicted stroke risk (%):", round(risk * 100, 2), "%")
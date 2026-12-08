"""
routes/prediction.py
---------------------
Defines the /predict endpoint logic.
"""

import logging

from fastapi import APIRouter, HTTPException
from app.schemas import PatientInput, PredictionOutput
from src.predict import predict_risk


router = APIRouter()
logger = logging.getLogger(__name__)


def risk_to_level(score: float) -> str:
    if score < 0.3:
        return "Low"
    elif score < 0.6:
        return "Medium"
    else:
        return "High"


@router.post("/predict", response_model=PredictionOutput)
def predict(patient: PatientInput):

    patient_data = patient.model_dump()

    try:
        score = predict_risk(patient_data)
    except Exception:
        logger.exception("Stroke prediction inference failed")
        raise HTTPException(
            status_code=503,
            detail="Prediction service is temporarily unavailable.",
        ) from None

    risk_level = risk_to_level(score)

    return PredictionOutput(
        risk_score=score,
        risk_level=risk_level
    )

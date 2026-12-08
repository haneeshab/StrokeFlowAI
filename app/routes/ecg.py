"""Experimental ECG input validation endpoint; it does not analyze or diagnose ECGs."""

from fastapi import APIRouter

from app.schemas import ECGMeasurementsInput, ECGSummaryResponse
from src.ecg import summarize_ecg_submission

router = APIRouter()


@router.post(
    "/ecg/summary",
    response_model=ECGSummaryResponse,
    summary="Validate optional ECG measurements",
    description=(
        "Validates manually supplied ECG measurements and reports present/missing "
        "fields. This experimental endpoint does not interpret ECGs and does not "
        "send ECG values to the stroke classifier."
    ),
)
def ecg_summary(measurements: ECGMeasurementsInput):
    summary = summarize_ecg_submission(measurements.model_dump())
    return {
        "status": "experimental_measurement_summary",
        **summary,
    }

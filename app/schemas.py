"""
schemas.py
-----------
Defines the shape of data the API expects (request) and returns (response).
FastAPI uses these models to validate incoming data and generate API docs.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.ecg import MEASUREMENT_LIMITS


class PatientInput(BaseModel):
    gender: Literal["Male", "Female", "Other"]
    age: float = Field(ge=0, le=120, allow_inf_nan=False)
    hypertension: int = Field(strict=True, ge=0, le=1)
    heart_disease: int = Field(strict=True, ge=0, le=1)
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(
        gt=0,
        le=1000,
        allow_inf_nan=False,
        description="Average glucose level in the dataset's units; engineering bounds 0–1000.",
    )
    bmi: float = Field(
        gt=0,
        le=100,
        allow_inf_nan=False,
        description="BMI in kg/m^2; broad engineering input bounds 0–100.",
    )
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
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
        }
    )


class PredictionOutput(BaseModel):
    risk_score: float = Field(
        description="Uncalibrated classifier score; not a clinical probability."
    )
    risk_level: str = Field(
        description="Illustrative output band using fixed demo cutoffs."
    )


class ECGMeasurementsInput(BaseModel):
    heart_rate_bpm: float | None = Field(
        default=None,
        strict=True,
        ge=MEASUREMENT_LIMITS["heart_rate_bpm"][0],
        le=MEASUREMENT_LIMITS["heart_rate_bpm"][1],
        allow_inf_nan=False,
        description="Optional measured heart rate in beats per minute.",
    )
    pr_interval_ms: float | None = Field(
        default=None,
        strict=True,
        ge=MEASUREMENT_LIMITS["pr_interval_ms"][0],
        le=MEASUREMENT_LIMITS["pr_interval_ms"][1],
        allow_inf_nan=False,
        description="Optional measured PR interval in milliseconds.",
    )
    qrs_duration_ms: float | None = Field(
        default=None,
        strict=True,
        ge=MEASUREMENT_LIMITS["qrs_duration_ms"][0],
        le=MEASUREMENT_LIMITS["qrs_duration_ms"][1],
        allow_inf_nan=False,
        description="Optional measured QRS duration in milliseconds.",
    )
    qt_interval_ms: float | None = Field(
        default=None,
        strict=True,
        ge=MEASUREMENT_LIMITS["qt_interval_ms"][0],
        le=MEASUREMENT_LIMITS["qt_interval_ms"][1],
        allow_inf_nan=False,
        description="Optional measured QT interval in milliseconds.",
    )
    qtc_interval_ms: float | None = Field(
        default=None,
        strict=True,
        ge=MEASUREMENT_LIMITS["qtc_interval_ms"][0],
        le=MEASUREMENT_LIMITS["qtc_interval_ms"][1],
        allow_inf_nan=False,
        description="Optional measured QTc interval in milliseconds.",
    )
    p_wave_duration_ms: float | None = Field(
        default=None,
        strict=True,
        ge=MEASUREMENT_LIMITS["p_wave_duration_ms"][0],
        le=MEASUREMENT_LIMITS["p_wave_duration_ms"][1],
        allow_inf_nan=False,
        description="Optional measured P-wave duration in milliseconds.",
    )

    model_config = ConfigDict(extra="forbid")


class ECGMeasurementsSummary(BaseModel):
    measurements: dict[str, float]
    missing: list[str]


class ECGLeadSummary(BaseModel):
    minimum_mV: float
    maximum_mV: float
    mean_mV: float


class ECGWaveformSummary(BaseModel):
    sample_count: int
    lead_names: list[str]
    sampling_frequency_hz: float
    duration_seconds: float
    lead_summaries: dict[str, ECGLeadSummary]


class ECGSummaryResponse(BaseModel):
    status: Literal["experimental_measurement_summary"]
    clinical_interpretation: None = None
    measurements: ECGMeasurementsSummary
    waveform: ECGWaveformSummary | None
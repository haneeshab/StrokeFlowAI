"""Experimental ECG input validation and descriptive summaries.

This module validates engineering input constraints only. It does not interpret
ECGs, diagnose conditions, or interact with the stroke prediction model.
"""

import csv
import math
import os
from pathlib import Path

MEASUREMENT_LIMITS = {
    "heart_rate_bpm": (1.0, 300.0),
    "pr_interval_ms": (1.0, 1000.0),
    "qrs_duration_ms": (1.0, 1000.0),
    "qt_interval_ms": (1.0, 1500.0),
    "qtc_interval_ms": (1.0, 1500.0),
    "p_wave_duration_ms": (1.0, 1000.0),
}
SAMPLING_RATE_LIMITS_HZ = (50.0, 2000.0)
WAVEFORM_AMPLITUDE_LIMITS_MV = (-50.0, 50.0)
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_WAVEFORM_ROWS = 250_000
ALLOWED_LEADS = {
    "lead_i", "lead_ii", "lead_iii", "avr", "avl", "avf",
    "v1", "v2", "v3", "v4", "v5", "v6",
}


class ECGValidationError(ValueError):
    """Raised when an ECG input violates documented engineering constraints."""


def _numeric_value(value, field_name, *, allow_missing, allow_text=False):
    if value is None or (allow_text and isinstance(value, str) and not value.strip()):
        if allow_missing:
            return None
        raise ECGValidationError(f"{field_name} is required.")

    allowed_types = (int, float, str) if allow_text else (int, float)
    if isinstance(value, bool) or not isinstance(value, allowed_types):
        raise ECGValidationError(f"{field_name} must be a numeric value.")

    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ECGValidationError(f"{field_name} must be a numeric value.") from exc

    if not math.isfinite(numeric_value):
        raise ECGValidationError(
            f"{field_name} must be finite; NaN and infinity are not allowed."
        )
    return numeric_value


def validate_measurements(values):
    """Validate optional structured ECG measurements and report missing fields."""
    unknown_fields = set(values) - set(MEASUREMENT_LIMITS)
    if unknown_fields:
        raise ECGValidationError(
            f"Unsupported ECG measurement field(s): {', '.join(sorted(unknown_fields))}."
        )

    validated = {}
    missing = []
    for field_name, (minimum, maximum) in MEASUREMENT_LIMITS.items():
        value = _numeric_value(
            values.get(field_name),
            field_name.replace("_", " "),
            allow_missing=True,
        )
        if value is None:
            missing.append(field_name)
            continue
        if not minimum <= value <= maximum:
            raise ECGValidationError(
                f"{field_name.replace('_', ' ')} must be between "
                f"{minimum:g} and {maximum:g} for input validation."
            )
        validated[field_name] = value
    return {"measurements": validated, "missing": missing}


def _validated_sampling_rate(value):
    rate = _numeric_value(value, "Sampling frequency (Hz)", allow_missing=False)
    minimum, maximum = SAMPLING_RATE_LIMITS_HZ
    if not minimum <= rate <= maximum:
        raise ECGValidationError(
            f"Sampling frequency must be between {minimum:g} and {maximum:g} Hz."
        )
    return rate


def summarize_waveform_csv(file_path, sampling_frequency_hz):
    """Validate a time_s + lead-in-mV CSV and return descriptive statistics."""
    if not isinstance(file_path, (str, os.PathLike)):
        raise ECGValidationError("Select an ECG CSV file.")

    path = Path(file_path)
    if path.suffix.lower() != ".csv":
        raise ECGValidationError("ECG waveform uploads must use a .csv file.")
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise ECGValidationError("The selected ECG file could not be read.") from exc
    if file_size == 0:
        raise ECGValidationError("The selected ECG CSV file is empty.")
    if file_size > MAX_CSV_BYTES:
        raise ECGValidationError(
            f"The ECG CSV must be no larger than {MAX_CSV_BYTES // (1024 * 1024)} MB."
        )

    rate = _validated_sampling_rate(sampling_frequency_hz)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ECGValidationError("The ECG CSV must contain a header row.")
            headers = [header.strip().lower() for header in reader.fieldnames]
            if len(headers) != len(set(headers)):
                raise ECGValidationError("The ECG CSV contains duplicate column names.")
            if "time_s" not in headers:
                raise ECGValidationError("The ECG CSV must contain a time_s column.")

            lead_columns = [name for name in headers if name in ALLOWED_LEADS]
            unexpected = set(headers) - {"time_s"} - ALLOWED_LEADS
            if unexpected:
                raise ECGValidationError(
                    "Unsupported CSV column(s): " + ", ".join(sorted(unexpected)) + "."
                )
            if not lead_columns:
                raise ECGValidationError(
                    "The ECG CSV must contain at least one named lead column "
                    "(for example, lead_ii); signal values must be in mV."
                )

            times = []
            lead_values = {lead: [] for lead in lead_columns}
            for row_number, row in enumerate(reader, start=2):
                if row_number - 1 > MAX_WAVEFORM_ROWS:
                    raise ECGValidationError(
                        f"The ECG CSV must not exceed {MAX_WAVEFORM_ROWS} samples."
                    )
                if None in row or any(value is None for value in row.values()):
                    raise ECGValidationError(
                        f"Row {row_number} has missing or extra CSV values."
                    )
                normalized_row = {
                    key.strip().lower(): value for key, value in row.items()
                }
                time_value = _numeric_value(
                    normalized_row.get("time_s"),
                    f"Row {row_number} time_s",
                    allow_missing=False,
                    allow_text=True,
                )
                if time_value < 0:
                    raise ECGValidationError(
                        f"Row {row_number} time_s must not be negative."
                    )
                times.append(time_value)

                for lead in lead_columns:
                    amplitude = _numeric_value(
                        normalized_row.get(lead),
                        f"Row {row_number} {lead}",
                        allow_missing=False,
                        allow_text=True,
                    )
                    low, high = WAVEFORM_AMPLITUDE_LIMITS_MV
                    if not low <= amplitude <= high:
                        raise ECGValidationError(
                            f"Row {row_number} {lead} must be between "
                            f"{low:g} and {high:g} mV for input validation."
                        )
                    lead_values[lead].append(amplitude)
    except ECGValidationError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ECGValidationError("The ECG CSV is malformed or could not be read.") from exc

    if len(times) < 2:
        raise ECGValidationError("The ECG CSV must contain at least two samples.")

    intervals = [later - earlier for earlier, later in zip(times, times[1:])]
    if any(interval <= 0 for interval in intervals):
        raise ECGValidationError("ECG timestamps must be strictly increasing.")

    expected_interval = 1.0 / rate
    if any(
        abs(interval - expected_interval) / expected_interval > 0.1
        for interval in intervals
    ):
        raise ECGValidationError(
            "ECG timestamp spacing does not match the supplied sampling frequency "
            "within the 10% engineering tolerance."
        )

    summaries = {}
    for lead, values in lead_values.items():
        summaries[lead] = {
            "minimum_mV": min(values),
            "maximum_mV": max(values),
            "mean_mV": sum(values) / len(values),
        }

    return {
        "sample_count": len(times),
        "lead_names": lead_columns,
        "sampling_frequency_hz": rate,
        "duration_seconds": times[-1] - times[0],
        "lead_summaries": summaries,
    }


def summarize_ecg_submission(measurement_values, file_path=None, sampling_frequency_hz=None):
    """Validate available ECG inputs and return a non-diagnostic summary."""
    measurement_result = validate_measurements(measurement_values)
    waveform_result = None
    if file_path is not None:
        waveform_result = summarize_waveform_csv(file_path, sampling_frequency_hz)
    elif sampling_frequency_hz not in (None, ""):
        raise ECGValidationError(
            "Select an ECG CSV file or leave sampling frequency empty."
        )
    return {
        "measurements": measurement_result,
        "waveform": waveform_result,
    }

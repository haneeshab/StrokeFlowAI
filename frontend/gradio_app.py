"""
gradio_app.py
-------------
StrokeFlow Dashboard

A polished dashboard for:
1. Entering patient information
2. Predicting stroke risk
3. Displaying risk level with a visual gauge
4. Providing a resource allocation recommendation

Run from the project root:

    python -m frontend.gradio_app
"""

import logging
from html import escape

import gradio as gr
from pydantic import ValidationError

from app.schemas import PatientInput
from src.ecg import ECGValidationError, MEASUREMENT_LIMITS, summarize_ecg_submission
from src.predict import predict_risk

logger = logging.getLogger(__name__)

RISK_CONFIG = {
    "Low": {
        "color": "#10b981",
        "bg": "#ecfdf5",
        "border": "#a7f3d0",
        "headline": "Lower Score Band",
        "recommendation": (
            "This score is below the illustrative 30% demo cutoff. "
            "It is not calibrated for clinical decision-making."
        ),
    },
    "Medium": {
        "color": "#f59e0b",
        "bg": "#fffbeb",
        "border": "#fde68a",
        "headline": "Intermediate Score Band",
        "recommendation": (
            "This score falls between the illustrative demo cutoffs. "
            "It is not calibrated for clinical decision-making."
        ),
    },
    "High": {
        "color": "#ef4444",
        "bg": "#fef2f2",
        "border": "#fecaca",
        "headline": "Higher Score Band",
        "recommendation": (
            "This score is above the illustrative 60% demo cutoff. "
            "It is not a diagnosis or a clinical triage recommendation."
        ),
    },
}

DASHBOARD_ICONS = {
    "category": '<circle cx="12" cy="12" r="9"/><path d="M12 3v9l6.4 6.4"/>',
    "probability": '<path d="M3 3v18h18"/><path d="m7 14 4-4 4 4 6-7"/>',
    "age": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 11h18"/>',
    "hypertension": '<path d="M20.8 8.6c0 5.2-8.8 11.4-8.8 11.4S3.2 13.8 3.2 8.6A4.6 4.6 0 0 1 12 6.4a4.6 4.6 0 0 1 8.8 2.2Z"/><path d="M4 12h4l2-3 3 6 2-3h5"/>',
    "heart": '<path d="M20.8 8.6c0 5.2-8.8 11.4-8.8 11.4S3.2 13.8 3.2 8.6A4.6 4.6 0 0 1 12 6.4a4.6 4.6 0 0 1 8.8 2.2Z"/>',
    "glucose": '<path d="M12 22s8-4.4 8-12A8 8 0 0 0 4 10c0 7.6 8 12 8 12Z"/><path d="M9 12h6"/>',
    "bmi": '<path d="M4 19a8 8 0 1 1 16 0"/><path d="m12 13 3-3M5 19h14"/><path d="M8 13l1 1M16 13l-1 1"/>',
    "smoking": '<path d="M3 15h18v4H3z"/><path d="M7 15v4M18 15v4M16 11c0-1.5 2-1.5 2-3s-2-1.5-2-3"/>',
}


def dashboard_icon(name: str) -> str:
    return (
        f'<svg class="dash-icon" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{DASHBOARD_ICONS[name]}</svg>'
    )


def classify(risk: float) -> str:
    if risk < 0.3:
        return "Low"
    elif risk < 0.6:
        return "Medium"
    return "High"


def run_prediction(
    gender,
    age,
    hypertension,
    heart_disease,
    ever_married,
    work_type,
    residence_type,
    avg_glucose_level,
    bmi,
    smoking_status,
):

    hypertension_value = {"Yes": 1, "No": 0}.get(hypertension)
    heart_disease_value = {"Yes": 1, "No": 0}.get(heart_disease)

    patient = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension_value,
        "heart_disease": heart_disease_value,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status,
    }

    try:
        patient = PatientInput.model_validate(patient).model_dump()
    except ValidationError as exc:
        errors = exc.errors(include_input=False)
        messages = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in errors
        )
        return (
            '<div class="risk-card input-error"><strong>Input needs attention</strong>'
            f"<p>{escape(messages)}</p></div>",
            '<div class="reco-card"><p class="reco-text">No score context is available.</p></div>',
            '<div class="dash-card"><p class="reco-text">No prediction was generated.</p></div>',
        )

    try:
        risk = predict_risk(patient)
        status = classify(risk)
        cfg = RISK_CONFIG[status]
        pct = max(0.0, min(1.0, risk)) * 100

        result_html = f"""
        <div class="risk-card" style="background:{cfg['bg']}; border-color:{cfg['border']};">
            <div class="risk-card-top">
                <span class="risk-title">Stroke Classifier Output</span>
                <span class="risk-badge" style="background:{cfg['color']};">
                    <span class="risk-indicator" aria-hidden="true" style="background:{cfg['color']};"></span>
                    {cfg['headline'].upper()}
                </span>
            </div>

            <div class="risk-score" style="color:{cfg['color']};">
                {risk:.3f}
            </div>
            <div class="risk-score-label">Uncalibrated model score (0 to 1)</div>

            <div class="gauge-track">
                <div class="gauge-fill" style="width:{pct:.1f}%; background:{cfg['color']};"></div>
            </div>
            <div class="gauge-scale">
                <span>0.0</span><span>0.3</span><span>0.6</span><span>1.0</span>
            </div>
        </div>
        """

        recommendation_html = f"""
        <div class="reco-card" style="background:{cfg['bg']}; border-color:{cfg['border']};">
            <div class="risk-title">Illustrative Score Context</div>
            <div class="reco-pill" style="background:{cfg['color']};">{cfg['headline']}</div>
            <p class="reco-text">{cfg['recommendation']}</p>
        </div>
        """

        dashboard_html = f"""
        <div class="dash-card">
            <div class="risk-title">Submitted Input Summary</div>
            <div class="dash-grid">
                <div class="dash-item">{dashboard_icon("category")}<div><b>Demo Score Band</b><p style="color:{cfg['color']};">{cfg['headline']}</p></div></div>
                <div class="dash-item">{dashboard_icon("probability")}<div><b>Raw Model Score</b><p>{risk:.3f}</p></div></div>
                <div class="dash-item">{dashboard_icon("age")}<div><b>Age</b><p>{age} years</p></div></div>
                <div class="dash-item">{dashboard_icon("hypertension")}<div><b>Hypertension</b><p>{hypertension}</p></div></div>
                <div class="dash-item">{dashboard_icon("heart")}<div><b>Heart Disease</b><p>{heart_disease}</p></div></div>
                <div class="dash-item">{dashboard_icon("glucose")}<div><b>Glucose Level</b><p>{avg_glucose_level}</p></div></div>
                <div class="dash-item">{dashboard_icon("bmi")}<div><b>BMI</b><p>{bmi}</p></div></div>
                <div class="dash-item">{dashboard_icon("smoking")}<div><b>Smoking</b><p>{smoking_status}</p></div></div>
            </div>
        </div>
        """

        return result_html, recommendation_html, dashboard_html

    except Exception:
        logger.exception("Stroke classifier inference failed")

        error_html = f"""
        <div class="risk-card" style="background:#fef2f2; border-color:#fecaca;">
            <div class="risk-title">Prediction Unavailable</div>
            <p class="reco-text">The model could not generate a result. Please review the inputs and try again later.</p>
        </div>
        """
        empty_reco = """
        <div class="reco-card">
            <div class="risk-title">Illustrative Score Context</div>
            <p class="reco-text">No score context is available.</p>
        </div>
        """
        empty_dash = """
        <div class="dash-card">
            <p class="reco-text">Unable to generate dashboard.</p>
        </div>
        """
        return error_html, empty_reco, empty_dash


ECG_FIELD_LABELS = {
    "heart_rate_bpm": "Heart rate (bpm)",
    "pr_interval_ms": "PR interval (ms)",
    "qrs_duration_ms": "QRS duration (ms)",
    "qt_interval_ms": "QT interval (ms)",
    "qtc_interval_ms": "QTc interval (ms)",
    "p_wave_duration_ms": "P-wave duration (ms)",
}


def run_ecg_summary(
    heart_rate_bpm,
    pr_interval_ms,
    qrs_duration_ms,
    qt_interval_ms,
    qtc_interval_ms,
    p_wave_duration_ms,
    waveform_file,
    sampling_frequency_hz,
):
    """Validate and summarize ECG inputs independently of stroke inference."""
    measurements = {
        "heart_rate_bpm": heart_rate_bpm,
        "pr_interval_ms": pr_interval_ms,
        "qrs_duration_ms": qrs_duration_ms,
        "qt_interval_ms": qt_interval_ms,
        "qtc_interval_ms": qtc_interval_ms,
        "p_wave_duration_ms": p_wave_duration_ms,
    }

    try:
        summary = summarize_ecg_submission(
            measurements,
            waveform_file,
            sampling_frequency_hz,
        )
    except ECGValidationError as exc:
        return (
            '<div class="ecg-result ecg-error"><strong>Input needs attention</strong>'
            f"<p>{escape(str(exc))}</p></div>"
        )
    except Exception:
        logger.exception("ECG input summary failed")
        return (
            '<div class="ecg-result ecg-error"><strong>Summary unavailable</strong>'
            "<p>The ECG inputs could not be summarized. Check the file and inputs.</p></div>"
        )

    measurement_result = summary["measurements"]
    rendered_fields = []
    for field_name, label in ECG_FIELD_LABELS.items():
        value = measurement_result["measurements"].get(field_name)
        display_value = "Not provided" if value is None else f"{value:g} {label.rsplit('(', 1)[-1].rstrip(')')}"
        rendered_fields.append(
            f"<li><span>{escape(label)}</span><strong>{escape(display_value)}</strong></li>"
        )

    if measurement_result["missing"]:
        missing_labels = ", ".join(
            ECG_FIELD_LABELS[field_name]
            for field_name in measurement_result["missing"]
        )
        missing_message = (
            "<p>Missing measurements are left unspecified (not treated as zero): "
            f"{escape(missing_labels)}.</p>"
        )
    else:
        missing_message = "<p>All structured measurement fields were provided.</p>"

    waveform = summary["waveform"]
    if waveform is None:
        waveform_html = (
            "<p>No waveform file supplied. Structured values are measurements only; "
            "no ECG interpretation was performed.</p>"
        )
    else:
        lead_items = []
        for lead, values in waveform["lead_summaries"].items():
            lead_items.append(
                f"<li><strong>{escape(lead)}</strong>: "
                f"{values['minimum_mV']:.4g} to {values['maximum_mV']:.4g} mV "
                f"(mean {values['mean_mV']:.4g} mV)</li>"
            )
        waveform_html = (
            "<p>CSV format and signal values passed engineering input checks. "
            "This is a descriptive summary only; no filtering, feature extraction, "
            "or waveform interpretation was performed.</p>"
            f"<p>{waveform['sample_count']} samples across "
            f"{len(waveform['lead_names'])} lead(s); "
            f"{waveform['sampling_frequency_hz']:g} Hz; "
            f"{waveform['duration_seconds']:.4g} seconds.</p>"
            f"<ul>{''.join(lead_items)}</ul>"
        )

    return (
        '<div class="ecg-result">'
        "<strong>Experimental ECG input summary — not a diagnosis</strong>"
        f"<ul>{''.join(rendered_fields)}</ul>"
        f"{missing_message}"
        f"{waveform_html}"
        "<p>ECG values are separate from and do not affect the stroke classifier score.</p>"
        "</div>"
    )


custom_css = """

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif !important;
}


body {
    background: #f1f5f9;
}

.gradio-container {
    max-width: 1180px !important;
    margin: auto !important;
    background: transparent !important;
}


#main-header {
    text-align: center;
    padding: 36px 30px;
    border-radius: 22px;
    background: #1e3a8a;
    box-shadow: 0 8px 24px rgba(30, 58, 138, 0.16);
    margin-bottom: 26px;
    position: relative;
    overflow: hidden;
}

#main-header h1 {
    color: #ffffff;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 8px;
    letter-spacing: -0.5px;
}

#main-header p {
    color: #dbeafe;
    font-size: 16px;
    font-weight: 500;
}


.section-header {
    background: white !important;
    border-radius: 16px !important;
    padding: 16px 22px !important;
    margin-top: 18px !important;
    margin-bottom: 16px !important;
    border: 1px solid #e2e8f0 !important;
    border-left: 5px solid #4f46e5 !important;
    box-shadow: 0 4px 18px rgba(30, 41, 59, 0.06) !important;
}

.section-header h2 {
    color: #1e293b !important;
    font-weight: 700 !important;
    font-size: 19px !important;
    margin-bottom: 2px !important;
}

.section-header p {
    color: #64748b !important;
    font-size: 13.5px !important;
}



.input-card {
    background: white !important;
    border-radius: 18px !important;
    padding: 22px !important;
    border: 1px solid #e2e8f0 !important;
    box-shadow: 0 6px 22px rgba(30, 41, 59, 0.05) !important;
}

label span {
    color: #334155 !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
}

/* Text / number / dropdown inputs ONLY — radio & checkbox are styled
   separately below so their checked-state indicator is never hidden. */
input[type="text"],
input[type="number"],
input[type="email"],
input[type="password"],
input[type="search"],
textarea,
select {
    background-color: #f8fafc !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
}

input[type="text"]:focus,
input[type="number"]:focus,
textarea:focus,
select:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15) !important;
}

.wrap { background-color: transparent !important; }

fieldset {
    background-color: transparent !important;
    border: none !important;
    padding: 4px 0 !important;
}

/* =====================================================
   RADIO / CHECKBOX PILLS
   (Gender, Hypertension, Heart Disease, Married, Residence)
   :has() ties each pill's highlight directly to its own
   <input checked> state, so one group can never visually
   affect another, and Gradio's own class names don't matter.
===================================================== */

fieldset label,
.wrap label {
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
    background: #f8fafc !important;
    border: 1.5px solid #e2e8f0 !important;
    border-radius: 10px !important;
    padding: 9px 16px !important;
    margin: 4px 6px 4px 0 !important;
    cursor: pointer !important;
    transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease !important;
}

fieldset label:hover,
.wrap label:hover {
    border-color: #a5b4fc !important;
    background: #eef2ff !important;
}

fieldset label:has(input:checked),
.wrap label:has(input:checked) {
    background: #eef2ff !important;
    border-color: #4f46e5 !important;
    box-shadow: 0 2px 8px rgba(79, 70, 229, 0.15) !important;
}

fieldset label:has(input:checked) span,
.wrap label:has(input:checked) span {
    color: #4338ca !important;
    font-weight: 700 !important;
}

input[type="radio"],
input[type="checkbox"] {
    accent-color: #4f46e5 !important;
    width: 16px !important;
    height: 16px !important;
    margin: 0 !important;
    flex-shrink: 0 !important;
}


#predict-button {
    background: #4f46e5 !important;
    color: white !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    border-radius: 14px !important;
    padding: 16px !important;
    border: none !important;
    box-shadow: 0 10px 25px rgba(79, 70, 229, 0.3) !important;
    transition: 0.25s !important;
}

#predict-button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 30px rgba(79, 70, 229, 0.4) !important;
}


.risk-card, .reco-card, .dash-card {
    background: white;
    border-radius: 18px;
    padding: 22px 24px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 8px 25px rgba(30, 41, 59, 0.06);
    min-height: 100%;
    box-sizing: border-box;
}

.risk-title {
    font-size: 15px;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 14px;
    display: block;
}

.risk-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 6px;
}

.risk-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    color: white;
    font-size: 12px;
    font-weight: 700;
    padding: 6px 12px;
    border-radius: 999px;
    letter-spacing: 0.3px;
}

.risk-indicator {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.35);
}

.risk-score {
    font-size: 46px;
    font-weight: 800;
    line-height: 1.1;
    margin-top: 6px;
}

.risk-score-label {
    color: #64748b;
    font-size: 13px;
    margin-bottom: 16px;
}

.ecg-result {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    color: #334155;
    padding: 16px 18px;
    line-height: 1.6;
}

.ecg-result ul {
    margin: 10px 0;
    padding-left: 20px;
}

.ecg-result li {
    margin: 4px 0;
}

.ecg-error, .input-error {
    background: #fff7ed;
    border-color: #fdba74;
}

.gauge-track {
    width: 100%;
    height: 12px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
}

.gauge-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s ease;
}

.gauge-scale {
    display: flex;
    justify-content: space-between;
    color: #94a3b8;
    font-size: 11px;
    margin-top: 6px;
}

.reco-pill {
    display: inline-block;
    color: white;
    font-size: 12px;
    font-weight: 700;
    padding: 6px 14px;
    border-radius: 999px;
    margin-bottom: 12px;
}

.reco-text {
    color: #334155;
    font-size: 14.5px;
    line-height: 1.6;
}

.dash-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 14px;
}

.dash-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    background: #f8fafc;
    border: 1px solid #eef2f7;
    border-radius: 12px;
    padding: 12px 14px;
}

.dash-icon {
    width: 20px;
    height: 20px;
    flex-shrink: 0;
    color: #4f46e5;
}

.dash-item b {
    display: block;
    color: #64748b;
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.3px;
}

.dash-item p {
    color: #1e293b;
    font-size: 15px;
    font-weight: 700;
    margin: 2px 0 0 0;
}


#footer {
    text-align: center;
    color: #94a3b8;
    padding: 22px;
    font-size: 12.5px;
    line-height: 1.6;
}


.dark, body.dark, .gradio-container.dark {
    background: #f1f5f9 !important;
    color: #0f172a !important;
}

.dark .input-card,
.dark .section-header,
.dark .risk-card,
.dark .reco-card,
.dark .dash-card,
.dark .dash-item {
    background: white !important;
    color: #0f172a !important;
}

.dark label span,
.dark .section-header h2,
.dark .risk-title,
.dark .dash-item p {
    color: #1e293b !important;
}

.dark .section-header p,
.dark .reco-text,
.dark .dash-item b {
    color: #64748b !important;
}

.dark input[type="text"],
.dark input[type="number"],
.dark textarea,
.dark select {
    background-color: #f8fafc !important;
    color: #0f172a !important;
    border-color: #cbd5e1 !important;
}

.dark .gr-panel,
.gr-panel,
.dark .form,
.dark .block,
.form,
.block {
    background: white !important;
    border-color: #e2e8f0 !important;
}

/* Keep the radio/checkbox pill wrapper areas transparent so the
   individual pill labels (styled above) are what shows through. */
.dark .wrap,
.dark fieldset,
.wrap,
fieldset {
    background: transparent !important;
    border-color: transparent !important;
}
"""

force_light_js = """
function forceLightTheme() {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'light') {
        url.searchParams.set('__theme', 'light');
        window.location.replace(url.href);
    }
}
"""

with gr.Blocks(
    title="StrokeFlow Dashboard",
) as demo:


    gr.HTML(
        """
        <div id="main-header">
            <h1>StrokeFlow Dashboard</h1>
            <p>Educational classifier demonstration; not for clinical use</p>
        </div>
        """
    )


    gr.HTML(
        """
        <div class="section-header">
            <h2>Example Features</h2>
            <p>Enter example values for the tabular classifier demonstration.</p>
        </div>
        """
    )

    with gr.Row():

        with gr.Column(elem_classes="input-card"):

            gender = gr.Radio(
                choices=["Male", "Female", "Other"],
                label="Gender",
                value="Male",
            )

            age = gr.Number(
                label="Age",
                value=50,
                minimum=0,
                maximum=120,
            )

            hypertension = gr.Radio(
                choices=["Yes", "No"],
                label="Hypertension",
                info="Does the patient have hypertension?",
                value="No",
            )

            heart_disease = gr.Radio(
                choices=["Yes", "No"],
                label="Heart Disease",
                info="Does the patient have heart disease?",
                value="No",
            )

            ever_married = gr.Radio(
                choices=["Yes", "No"],
                label="Ever Married",
                value="No",
            )

        with gr.Column(elem_classes="input-card"):

            work_type = gr.Dropdown(
                choices=[
                    "Private",
                    "Self-employed",
                    "Govt_job",
                    "children",
                    "Never_worked",
                ],
                label="Work Type",
                value="Private",
            )

            residence_type = gr.Radio(
                choices=["Urban", "Rural"],
                label="Residence Type",
                value="Urban",
            )

            avg_glucose_level = gr.Number(
                label="Average Glucose Level (dataset units)",
                value=100,
                minimum=0.001,
                maximum=1000,
            )

            bmi = gr.Number(
                label="BMI (kg/m²)",
                value=25,
                minimum=0.001,
                maximum=100,
            )

            smoking_status = gr.Dropdown(
                choices=[
                    "formerly smoked",
                    "never smoked",
                    "smokes",
                    "Unknown",
                ],
                label="Smoking Status",
                value="never smoked",
            )


    predict_button = gr.Button(
        "Generate Demo Score",
        variant="primary",
        elem_id="predict-button",
        size="lg",
    )


    gr.HTML(
        """
        <div class="section-header">
            <h2>Prediction Dashboard</h2>
            <p>Review the uncalibrated model score and illustrative score band.</p>
        </div>
        """
    )

    with gr.Row():

        with gr.Column():
            prediction_output = gr.HTML(
                """
                <div class="risk-card">
                    <span class="risk-title">Stroke Classifier Output</span>
                    <p class="reco-text">Enter example features above and click <b>Generate Demo Score</b>.</p>
                </div>
                """
            )

        with gr.Column():
            recommendation_output = gr.HTML(
                """
                <div class="reco-card">
                    <span class="risk-title">Illustrative Score Context</span>
                    <p class="reco-text">The demo score band will appear here.</p>
                </div>
                """
            )


    dashboard_output = gr.HTML(
        """
        <div class="dash-card">
            <span class="risk-title">Submitted Input Summary</span>
            <p class="reco-text">No prediction available yet.</p>
        </div>
        """
    )

    gr.HTML(
        """
        <div class="section-header">
            <h2>Experimental ECG Measurements</h2>
            <p>Optional measurement validation and descriptive waveform summary.
            ECG inputs are not sent to or used by the stroke classifier.</p>
        </div>
        """
    )
    gr.Markdown(
        "Leave unknown measurements empty; blank is not treated as zero. "
        "Limits below are broad engineering input checks, not clinical or diagnostic thresholds."
    )

    with gr.Row():
        with gr.Column(elem_classes="input-card"):
            ecg_heart_rate = gr.Number(
                label="Heart rate (bpm)",
                value=None,
                minimum=MEASUREMENT_LIMITS["heart_rate_bpm"][0],
                maximum=MEASUREMENT_LIMITS["heart_rate_bpm"][1],
            )
            ecg_pr_interval = gr.Number(
                label="PR interval (ms)",
                value=None,
                minimum=MEASUREMENT_LIMITS["pr_interval_ms"][0],
                maximum=MEASUREMENT_LIMITS["pr_interval_ms"][1],
            )
            ecg_qrs_duration = gr.Number(
                label="QRS duration (ms)",
                value=None,
                minimum=MEASUREMENT_LIMITS["qrs_duration_ms"][0],
                maximum=MEASUREMENT_LIMITS["qrs_duration_ms"][1],
            )
        with gr.Column(elem_classes="input-card"):
            ecg_qt_interval = gr.Number(
                label="QT interval (ms)",
                value=None,
                minimum=MEASUREMENT_LIMITS["qt_interval_ms"][0],
                maximum=MEASUREMENT_LIMITS["qt_interval_ms"][1],
            )
            ecg_qtc_interval = gr.Number(
                label="QTc interval (ms)",
                value=None,
                minimum=MEASUREMENT_LIMITS["qtc_interval_ms"][0],
                maximum=MEASUREMENT_LIMITS["qtc_interval_ms"][1],
            )
            ecg_p_wave_duration = gr.Number(
                label="P-wave duration (ms)",
                value=None,
                minimum=MEASUREMENT_LIMITS["p_wave_duration_ms"][0],
                maximum=MEASUREMENT_LIMITS["p_wave_duration_ms"][1],
            )

    waveform_file = gr.File(
        label="Optional ECG waveform CSV",
        file_types=[".csv"],
        type="filepath",
    )
    gr.Markdown(
        "CSV format: `time_s` plus one or more columns named `lead_i`, `lead_ii`, "
        "`lead_iii`, `avr`, `avl`, `avf`, or `v1`–`v6`. Signal values must be in mV. "
        "Supply the sampling frequency; only basic format, finiteness, amplitude, "
        "and timestamp-spacing checks are performed."
    )
    ecg_sampling_frequency = gr.Number(
        label="Waveform sampling frequency (Hz)",
        value=None,
        minimum=50,
        maximum=2000,
    )
    ecg_summary_button = gr.Button(
        "Validate and summarize ECG inputs",
        variant="secondary",
    )
    ecg_summary_output = gr.HTML(
        """
        <div class="ecg-result">
            <p>ECG values are optional. No measurements or waveform summary is available yet.</p>
        </div>
        """
    )

    ecg_summary_button.click(
        fn=run_ecg_summary,
        inputs=[
            ecg_heart_rate,
            ecg_pr_interval,
            ecg_qrs_duration,
            ecg_qt_interval,
            ecg_qtc_interval,
            ecg_p_wave_duration,
            waveform_file,
            ecg_sampling_frequency,
        ],
        outputs=ecg_summary_output,
    )

    predict_button.click(
        fn=run_prediction,
        inputs=[
            gender,
            age,
            hypertension,
            heart_disease,
            ever_married,
            work_type,
            residence_type,
            avg_glucose_level,
            bmi,
            smoking_status,
        ],
        outputs=[
            prediction_output,
            recommendation_output,
            dashboard_output,
        ],
    )

    gr.HTML(
        """
        <div id="footer">
            StrokeFlow • Educational classifier demonstration
            <br>
            This uncalibrated score is not a diagnosis, clinical probability, or substitute for professional medical advice.
        </div>
        """
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="violet",
            neutral_hue="slate",
        ),
        css=custom_css,
        js=force_light_js,
        max_file_size="5mb",
    )

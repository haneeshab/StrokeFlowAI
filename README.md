# StrokeFlow project handoff

## What this repository is

StrokeFlow is a small Python educational demo of a tabular binary classifier trained on a stroke dataset. It contains a Gradio dashboard, a FastAPI prediction API, an XGBoost inference artifact, training/preprocessing code, an exploratory notebook set, and Docker Compose configuration.

The displayed output is an **uncalibrated classifier score** with illustrative fixed bands. It is not a clinical probability, diagnosis, triage recommendation, or treatment/resource-allocation decision. This repository does not implement a production medical system.

This checkout is the **StrokeFlow internship project**. It is not the FlowMind system described in another task: there is no login, user/role model, process/task API, browser-based React/Vue frontend, or application database here.

## Stack and runtime components

- Python 3.11 container base images.
- Gradio Blocks UI in `frontend/gradio_app.py`.
- FastAPI API in `app/main.py` with Pydantic request/response types.
- XGBoost classifier loaded from a `joblib` bundle in `src/predict.py`.
- pandas and scikit-learn for data handling and preprocessing.
- MLflow for training-run tracking.
- Experimental ECG measurement and CSV input validation in `src/ecg.py`; this is separate from the stroke model.
- Docker Compose with three API configurations and one shared Gradio frontend.
- Regression tests use Python's built-in `unittest`; there is no pytest, JS package manager, or frontend build system declared.

## Architecture and request flow

1. The Gradio interface or an API caller submits demographic and clinical-tabular fields.
2. The API validates the request with `PatientInput` (`app/schemas.py`). Unknown categories, out-of-range values, non-finite numeric values, wrong binary flags, and unexpected properties are rejected with HTTP 422.
3. `app/routes/prediction.py` converts the validated model to a dictionary and calls `src.predict.predict_risk`.
4. `src/predict.py` lazily loads `models/stroke_model.joblib`, applies categorical encoders and feature ordering stored in the bundle, and calls the classifier's `predict_proba`.
5. The API returns `risk_score` and `risk_level`. The UI displays the raw score and a score band; its text explicitly labels these as uncalibrated and illustrative.

The Gradio app currently calls the same inference helper directly rather than calling the FastAPI endpoint. No patient history or prediction is persisted. `/health` is a liveness endpoint and does not verify that the model artifact can be loaded.

ECG input follows a separate flow: optional measurements or a CSV file → engineering validation → descriptive summary. ECG input is not passed to `predict_risk`, not saved, and does not change the stroke classifier output.

## Implemented behavior and scope boundaries

### Implemented

- Gradio form with gender, age, hypertension, heart disease, marital status, work type, residence, glucose, BMI, and smoking status.
- FastAPI endpoints:
  - `GET /` — service message.
  - `GET /health` — liveness and environment label.
  - `POST /predict` — validated input and model-backed score.
  - `POST /ecg/summary` — experimental structured ECG measurement validation and explicit missing-field summary; no diagnosis or model integration.
  - `/docs` and `/openapi.json` — FastAPI-generated documentation.
- A model-backed prediction path shared by the API and UI at the inference-helper level.
- Safe UI inference failure message; details are logged server-side rather than rendered in the browser.
- Safe 503 response when model file access fails.
- Training-data split before BMI imputation and category encoder fitting; class weighting rather than SMOTE on encoded nominal categories.
- Training refuses to overwrite an existing artifact. Use a new explicit artifact path for retraining.
- Gradio has an independent ECG section for optional measurements and validated ECG CSV summaries.
- CSV validation checks extension, size, columns, finite numeric values, sample frequency, monotonic timestamps, timestamp spacing, and broad signal amplitude limits.
- Two standalone allocation functions in `src/allocation.py`; these are **not called by the UI or API**.

### Not implemented

- Authentication, login/logout, roles, authorization, accounts, or protected mutations.
- Database, patient records, task/process creation or updates, migrations, or persistent metrics.
- ECG interpretation, ECG diagnosis, waveform filtering/feature extraction, or ECG model features.
- A React/Vue SPA, npm scripts, frontend TypeScript checks, frontend unit tests, or frontend production build.
- A real hospital resource-allocation workflow. The UI's score context is static explanatory copy; the optimizer module is separate and not integrated.
- Calibrated probability, validated clinical thresholds, model explanation, or real-world clinical validation.
- Real-time streaming, live clinical data ingestion, or production monitoring.

## Repository map

```text
app/
  main.py                 FastAPI application, root and health routes
  schemas.py              Input/output models and API validation
  routes/prediction.py    POST /predict and illustrative score-band mapping
  routes/ecg.py           POST /ecg/summary experimental validation endpoint
config/
  settings.py             Environment-driven API settings
frontend/
  gradio_app.py           Gradio interface and direct inference handler
src/
  predict.py              Model loading and one-record inference
  ecg.py                  ECG measurement/CSV engineering validation and summaries
  train_model.py          Canonical training entry point
  data_processing.py      Shared legacy data preprocessing utilities
  allocation.py           Standalone priority and PuLP allocation functions
models/
  stroke_model.joblib     Existing runtime model bundle (required)
data/raw/
  healthcare-dataset-stroke-data.csv
notebooks/
  01_eda.ipynb            Exploratory analysis
  02_preprocessing.ipynb  Historical preprocessing workflow
  03_model_training.ipynb Historical SMOTE-based workflow and saved outputs
  04_allocation_logic.ipynb Allocation examples
tests/
  test_hardening.py       API, UI, ECG, and training guard regression tests
Dockerfile.api            FastAPI image
Dockerfile.frontend       Gradio image
docker-compose.yml        Three API configs plus Gradio service
requirements.txt          Unpinned Python dependencies
CODEBASE_AUDIT_AND_IMPROVEMENT_PLAN.md
                           Earlier detailed audit/roadmap
```

## Local setup and run

Use the project root as the working directory. With Python 3.11 available:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start the API:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open another terminal in the project root and start Gradio:

```powershell
python -m frontend.gradio_app
```

The API defaults to `http://localhost:8000`; Gradio launches on port `7860`. The Gradio launch code binds to `0.0.0.0`; keep it on a trusted network and do not expose it publicly.

### Example API request

```powershell
$body = @{
    gender = "Male"
    age = 67
    hypertension = 0
    heart_disease = 1
    ever_married = "Yes"
    work_type = "Private"
    Residence_type = "Urban"
    avg_glucose_level = 228.69
    bmi = 36.6
    smoking_status = "formerly smoked"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
  -ContentType "application/json" -Body $body
```

The response contains a numeric `risk_score` and one of the illustrative bands `Low`, `Medium`, or `High`. A valid request does not mean the score is clinically meaningful or calibrated.

The API and UI enforce the same basic input bounds: age 0–120, glucose greater than 0 and at most 1000 in the dataset's units, BMI greater than 0 and at most 100 kg/m^2, and binary hypertension/heart-disease flags. These broad engineering bounds are input checks, not clinical thresholds.

### ECG measurement API

`POST /ecg/summary` accepts optional JSON measurements. Each field can be omitted or set to `null`; missing is reported as missing and is never replaced with zero:

```json
{
  "heart_rate_bpm": 72,
  "pr_interval_ms": null,
  "qrs_duration_ms": 90,
  "qt_interval_ms": null,
  "qtc_interval_ms": null,
  "p_wave_duration_ms": null
}
```

The endpoint returns the values received, fields not provided, `status: experimental_measurement_summary`, and `clinical_interpretation: null`. It does not call the stroke prediction model. Invalid fields, non-finite values, strings, unsupported keys, and values outside the engineering input limits receive HTTP 422.

## Docker configuration

Compose describes:

| Service | Host port | Container port | Environment config |
| --- | ---: | ---: | --- |
| `api-development` | 8000 | 8000 | `.env.development` |
| `api-staging` | 8001 | 8001 | `.env.staging` |
| `api-production` | 8002 | 8002 | `.env.production` |
| `frontend` | 7860 | 7860 | Gradio defaults |

Configuration names such as development/staging/production represent separate settings only; they do not provide authentication, monitoring, or readiness guarantees.

Validate Compose configuration (does not build images or start services):

```powershell
docker compose config --quiet
```

Build and run all services (not verified by this guide; run when Docker Desktop is available):

```powershell
docker compose up --build
```

Stop the stack:

```powershell
docker compose down
```

Both Dockerfiles copy `models/` into their images. `.gitignore` excludes `models/*.joblib`, so a clean checkout may not contain the required model. Check that the artifact is available before building; do not generate or replace it implicitly.

## Model, data, and evaluation notes

- The raw CSV is the commonly distributed healthcare stroke dataset with 5,110 rows, 249 positive labels, and 201 missing BMI values. The inspected file had no exact duplicate rows, ECG fields, ECG waveforms, or event timestamps.
- The prediction request rejects unknown categories, extra fields, non-finite numbers, and values beyond broad engineering input bounds; these bounds do not establish clinical validity.
- The runtime bundle contains a classifier, fitted label encoders, and feature order. It is loaded with `joblib`; only load artifacts from a trusted source.
- The score comes from `predict_proba`, but calibration is not established. Treat it as a raw model score.
- Fixed cutoffs at 0.30 and 0.60 produce demo bands only. They are not validated clinical operating thresholds.
- Inference checks that model scores are finite and within `[0, 1]`; API inference failures return a generic HTTP 503.
- The canonical training script uses a stratified random holdout because this dataset has no timestamp field. It cannot provide chronological evaluation.
- The script fits BMI imputation and category encoders using the training partition only and uses XGBoost class weighting. The resulting evaluation is not external or prospective validation.
- No claim of real-world model performance should be made. The older `notebooks/03_model_training.ipynb` contains a separate historical SMOTE workflow and saved metrics; it has not been reconciled with or rerun as part of the canonical script.
- `requirements.txt` is unpinned. A local prediction smoke test succeeded, but deserialization emitted an XGBoost legacy-pickle warning and a scikit-learn version-mismatch warning (artifact 1.9.0 versus runtime 1.7.2). This is not a compatibility guarantee; do not overwrite or retrain the existing artifact without a separately verified replacement.

## Experimental ECG input feature

The Gradio ECG section and `POST /ecg/summary` provide **input validation and descriptive summaries only**. They do not read patient records, diagnose or interpret ECGs, filter signals, extract ECG features, calculate a score, or affect the existing classifier. ECG data is not persisted.

### Structured measurements

The UI accepts optional:

| Field | Unit | Engineering input range |
| --- | --- | ---: |
| Heart rate | bpm | 1–300 |
| PR interval | ms | 1–1000 |
| QRS duration | ms | 1–1000 |
| QT interval | ms | 1–1500 |
| QTc interval | ms | 1–1500 |
| P-wave duration | ms | 1–1000 |

These are broad engineering input bounds to reject empty/invalid/implausible numeric values. They are **not clinical reference intervals or diagnostic thresholds**. Missing values remain explicitly missing, not zero. Values must be numeric and finite; booleans, strings, NaN, infinity, negatives, zero, and out-of-range values are rejected.

### Optional CSV waveform validation

The Gradio UI accepts a `.csv` up to 5 MB with a `time_s` column and one or more named lead columns: `lead_i`, `lead_ii`, `lead_iii`, `avr`, `avl`, `avf`, or `v1` through `v6`. Lead values must be numeric millivolts (`mV`); timestamps are numeric seconds. The user must supply the sampling frequency, constrained to 50–2000 Hz. The parser checks finite values, missing/extra cells, monotonic timestamps, timestamp spacing against the provided sampling rate (10% engineering tolerance), and signal amplitudes within -50 to +50 mV. Files exceeding 250,000 samples are rejected.

For accepted files the UI displays sample count, lead names, sampling frequency, duration, and per-lead minimum/maximum/mean. These are descriptive statistics only. No acquisition date, device provenance, filter, rhythm detection, diagnosis, or clinical interpretation is supplied. No waveform-upload API endpoint is provided; the API supports structured measurements only.

### Relationship to stroke prediction and data needs

The included training dataset has no ECG feature and no timestamps. The existing `stroke_model.joblib` was not retrained and receives no ECG values. Therefore **ECG does not influence the stroke score**. To investigate real model integration, first obtain a permitted dataset linking ECG measurements/waveforms to the defined stroke outcome for the same observations; define the prediction time/horizon; review provenance and missingness; split at the patient level before preprocessing; train a separate candidate artifact; compare it to a tabular-only baseline; and evaluate calibration, class-specific metrics, and external validity. No such ECG dataset is included or used here, and no ECG-enabled stroke model is claimed.

## Training safely

Training is not necessary to run the existing model-backed demo. The canonical script resolves its data path from the project directory and refuses to overwrite any existing target artifact.

To train a separate candidate artifact:

```powershell
python src/train_model.py --output models/stroke_model_candidate.joblib
```

This command performs an actual training run, writes an artifact, and uses MLflow. Run only when prepared to incur the compute/runtime and create the specified file. It does not update the runtime `stroke_model.joblib`.

## Tests and checks

Run regression tests:

```powershell
python -m unittest discover -s tests -v
```

There is no pytest installation required by these tests. No npm lint, TypeScript, frontend test, or frontend build command exists because the UI is Gradio/Python.

Latest verification in this workspace:

- `python -m unittest discover -s tests -v`: **22 tests passed**.
- In-memory Python syntax compilation: **14 project Python files passed** without writing bytecode.
- `docker compose config --quiet`: passed. No Docker image build or deployment was run.
- FastAPI `GET /`, `/health`, `/docs`, `/openapi.json`: 200; model-backed `POST /predict`: 200; ECG summary: 200; NaN input: 422.
- Gradio started with `python -m frontend.gradio_app`; `curl.exe -sS -o NUL -w "HTTP %{http_code}" http://127.0.0.1:7860` returned 200, and the HTML contained the StrokeFlow title. The server was stopped after this smoke check.
- Existing model-backed API inference returned a bounded score in the local smoke test; the XGBoost legacy-pickle and scikit-learn version-mismatch warnings above remain. The model was not overwritten or retrained.
- Other warnings remain from the installed Starlette/httpx TestClient integration, MLflow/Click deprecations, and Gradio's Windows event-loop cleanup.

After future changes, rerun these checks and report that run's results; do not copy results forward. Do not claim a Docker deployment, retraining result, or real-world model validation unless performed separately.

## Recent hardening context

The latest hardening pass in this checkout:

- Added strict API category/range/extra-field validation.
- Added a safe API response when model-file access fails.
- Added a sanitized 422 handler so non-standard JSON NaN/Infinity does not cause response serialization failure.
- Changed UI copy to distinguish uncalibrated model scores from clinical probabilities and static score context from resource allocation.
- Prevented raw inference exceptions from appearing in UI output.
- Updated Gradio theme/CSS/JS configuration to the launch method for the installed Gradio version.
- Fixed training paths, added class-count guards, split before fitting preprocessing, replaced SMOTE with class weighting, and prevented accidental artifact overwrite.
- Added `tests/test_hardening.py` and updated this README with verified scope and limitations.
- Added separate experimental ECG measurement/CSV engineering validation and summaries; this functionality does not call or alter stroke-model inference.
- Added `/ecg/summary`, documented request/response models, CSV upload size controls, and finite-range validation for inference scores.

## Five-minute internship demonstration

Use only approved, non-identifiable example values and an ECG measurement source you are authorized to use. Do not invent ECG values to imply clinical analysis.

1. **0:00–0:30 — Scope:** Explain this is a Python/Gradio + FastAPI tabular classifier demo, not a medical product; show the uncalibrated-score disclaimer.
2. **0:30–1:00 — Architecture:** Show the form/API → Pydantic → `src/predict.py` → existing XGBoost bundle flow. Explain no database/patient-record storage.
3. **1:00–1:30 — Launch:** Start API and Gradio using the commands above. Open `http://localhost:7860` and `http://localhost:8000/docs`.
4. **1:30–2:10 — Tabular demo:** Enter permitted example demographic/metabolic fields and select **Generate Demo Score**. Explain that fixed score bands are illustrative and not calibrated.
5. **2:10–2:35 — Validation:** Try an invalid API category or out-of-range value and show HTTP 422. UI numeric component limits provide basic input affordances; API validation is authoritative.
6. **2:35–3:35 — ECG demo:** Use the separate Experimental ECG Measurements section. Enter only known measurements from an approved source, leave unknown fields empty, and show that missing values are listed rather than treated as zero. Optionally upload a CSV conforming to the documented time/lead/unit schema and show its descriptive validation summary.
7. **3:35–4:05 — Separation:** Point out that the ECG result says it does not affect the classifier score. Optionally submit structured measurements to `POST /ecg/summary`. Explain that no paired ECG/outcome training data exists in this repository, so no ECG model integration is claimed.
8. **4:05–4:35 — API/tests:** Show `/docs`, `/ecg/summary`, and the unittest command/result.
9. **4:35–5:00 — Limitations/future scope:** Mention random rather than chronological evaluation due to absent timestamps, uncalibrated score, no external validation, and the paired-data requirement for evaluating ECG integration.

If no authorized ECG source or suitable CSV is available, demonstrate the missing-measurement state and explain the input contract; do not fabricate measurements or a diagnosis.

## Technical viva prompts and accurate answers

- **What is XGBoost?** A gradient-boosted decision-tree library used by the serialized tabular classifier; this project uses the existing fitted model for inference.
- **What does `predict_proba` mean here?** It is the classifier's class score output. Calibration is unverified, so this UI treats it as an uncalibrated model score, not a real-world probability.
- **How is preprocessing handled?** In canonical training, the split occurs first; BMI's mean and categorical encoders are fit from training rows and reused for the holdout. The fitted encoders and feature order are stored with the candidate model bundle.
- **How is imbalance handled?** The canonical training path uses XGBoost `scale_pos_weight`; the older notebook has a separate historical SMOTE workflow and is not the canonical path.
- **How is data leakage avoided?** The canonical script fits BMI imputation and category encoders after splitting, using training rows only. No temporal split is possible because the included CSV lacks event timestamps.
- **What metrics are evaluated?** The script computes accuracy, precision, recall, F1, and ROC-AUC on a stratified random holdout. No fresh training/evaluation should be claimed unless the training command was actually run.
- **How does ECG affect stroke prediction?** It does not. ECG is independently validated/summarized and never passed to `predict_risk`.
- **What does ECG waveform processing do?** It checks CSV layout, finite values, broad engineering bounds, and timestamp spacing, then reports descriptive sample/amplitude statistics. It does not filter or interpret an ECG.
- **What are the dataset limitations?** It has 5,110 rows, 249 positive stroke labels, missing BMI, no ECG variables, and no event timestamps; representativeness and clinical validity are not established by this demo.
- **What does API validation do?** Pydantic enforces known categories, numeric bounds, finite values, binary flags, and rejects extra keys with HTTP 422.
- **Why Gradio and FastAPI?** Gradio provides a quick Python UI; FastAPI exposes typed prediction and experimental ECG-measurement endpoints with generated OpenAPI docs.
- **How is the model artifact handled?** Inference loads a trusted local `joblib` bundle lazily. Training refuses to overwrite an existing artifact; artifact provenance/version compatibility across environments remains a limitation.
- **Is this clinically validated?** No. There is no calibration, external/prospective validation, ECG-integrated model, or clinical authorization.

## Safe scope for future work

Before making changes, confirm the requested project is this StrokeFlow repository and inspect its current state. Preserve the existing model unless explicitly asked to replace it and a separately verified candidate is available. Prefer small tests and focused changes. Keep ECG input and validation separate from stroke inference unless a suitable paired dataset and separately evaluated model are provided. Do not add patient-data storage, clinical recommendations, authentication, or unrelated FlowMind features without a separately defined requirement. Do not expose services publicly or use real patient information.

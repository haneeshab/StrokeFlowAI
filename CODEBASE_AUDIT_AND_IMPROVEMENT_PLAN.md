# Codebase Audit and Improvement Plan

**Audit scope:** read-only review of the current StrokeFlow project. No application code, data, model, or environment file was changed during this audit. The report itself is the requested deliverable. Environment-file contents were not inspected or printed.

> **Status:** This is a point-in-time audit from before the later hardening and experimental ECG work. Findings describing missing tests, unconstrained inputs, unescaped output, or absent ECG intake refer to that earlier state, not the current implementation. See [README.md](./README.md) for the current feature set, safety boundaries, and latest verification. ECG remains a separate descriptive validator and does not affect the stroke model.

## 1. Executive summary

At the time of this audit, StrokeFlow was a small Python project with a Gradio interface, a FastAPI prediction endpoint, and an XGBoost classifier for a binary stroke outcome. The current project has a regression test suite and a separate experimental ECG measurement/CSV validation flow; neither ECG nor the standalone resource-allocation module affects the classifier. There is still no patient database or identity system, and no ECG modeling, signal interpretation, or clinical functionality.

The project is suitable as an educational prototype, not a clinical decision system. The risk labels use arbitrary probability cutoffs, the UI calls classifier scores predicted probabilities without calibration evidence, and the model's training data contains no ECG information. It would be misleading to add ECG values to the current inference request and imply that they affect the existing model.

Most consequential findings:

1. **Training is not reproducible from the documented project-root invocation:** its relative data and output paths resolve to sibling directories outside the project.
2. **Fresh-checkout model availability is at risk:** `.gitignore` excludes `models/*.joblib`, even though inference requires that artifact. The current workspace has it, but a clean clone/package was not available to verify.
3. **The displayed “resource allocation” is static copy, not allocation logic.** The separate allocation module is not connected to the UI or API.
4. **The reported model evaluation is weak and incomplete:** a saved notebook output reports 34% recall, 14.7% precision, and 0.773 AUC on one random holdout; it is not a current reproducible run, and the score is not shown calibrated.
5. **ECG integration is unsupported by the present data/model.** The included dataset has no ECG measurements or waveforms. A defensible ECG feature requires a paired, task-appropriate dataset and retraining/evaluation, not just new form fields.
6. **Validation and output handling need hardening:** the API accepts broad unconstrained types, and the Gradio HTML output interpolates values and exception text without escaping.

The current frontend is visually more restrained after the separate emoji-cleanup change, but this audit does not count visual polish as evidence of clinical or model quality.

## 2. Actual project architecture and data flow

### Stack and entry points

- **Frontend:** Gradio Blocks in [`frontend/gradio_app.py`](./frontend/gradio_app.py), launched on port 7860.
- **API:** FastAPI in [`app/main.py`](./app/main.py), with one prediction route in [`app/routes/prediction.py`](./app/routes/prediction.py), settings in [`config/settings.py`](./config/settings.py), and Pydantic request/response types in [`app/schemas.py`](./app/schemas.py).
- **Inference:** [`src/predict.py`](./src/predict.py) loads `models/stroke_model.joblib` on first request and uses its model, categorical encoders, and feature order.
- **Training and preprocessing:** [`src/train_model.py`](./src/train_model.py) and [`src/data_processing.py`](./src/data_processing.py); training and EDA notebooks are under `notebooks/`.
- **Other logic:** [`src/allocation.py`](./src/allocation.py) contains two standalone allocation functions; no app endpoint or UI calls them.
- **Data/artifacts:** `data/raw/healthcare-dataset-stroke-data.csv` and `models/stroke_model.joblib` exist in the inspected workspace. Other data subfolders contain only `.gitkeep` files. No database or migrations are present.
- **Deployment:** [`docker-compose.yml`](./docker-compose.yml) describes three API configurations and one Gradio service. [`Dockerfile.api`](./Dockerfile.api) and [`Dockerfile.frontend`](./Dockerfile.frontend) install the same broad dependency manifest and copy application/model files.

### Prediction flow

1. The Gradio form collects ten demographic/clinical fields; the FastAPI route accepts the same ten fields.
2. The API validates required fields with Pydantic, converts the request to a dictionary, then calls `predict_risk`. The Gradio handler maps Yes/No fields to integers and calls the same function directly.
3. `predict_risk` loads the serialized bundle, transforms categorical values using stored `LabelEncoder` instances, orders fields according to `feature_order`, and returns `predict_proba(...)[0][1]`.
4. Both surfaces classify the returned value using cutoffs of 0.30 and 0.60. The UI displays the value as a percentage and emits a static recommendation based on the category.
5. The API returns only `risk_score` and `risk_level`. Neither surface saves patient records, exposes prediction provenance/model version, nor calls the allocation optimizer.

## 3. Features verified as implemented

- Gradio form and prediction display are wired to the real local inference function. The model bundle is loaded lazily, not replaced by a hardcoded prediction.
- FastAPI provides `/`, `/health`, and `POST /predict`; missing required request fields receive FastAPI/Pydantic validation errors.
- Inference applies the saved categorical encoders and feature ordering from the model bundle.
- The raw CSV is readable and contains 5,110 rows, 12 columns, 249 positive stroke labels (4.87%), and 201 missing BMI values (3.93%). These are aggregate metadata only; patient rows were not printed.
- `clean_data` drops `id` and fills BMI using the dataset mean. The training code uses a stratified random train/test split, applies SMOTE to training data only, fits XGBoost, logs metrics/parameters to MLflow, and writes a bundle.
- Development, staging, and production API service definitions and separate environment-file references are present. Their environment-file contents were not reviewed.
- The current frontend shows an educational/decision-support disclaimer and no longer uses decorative emojis in its visible labels/headings.

## 4. Incomplete, mocked, or missing features

- **ECG:** no ECG field, file upload, waveform support, ECG measurements, signal-quality check, model feature, or ECG-specific module exists. A repository-wide source search found no ECG-related implementation.
- **Patient management:** no patient identifiers in the API contract, persistence, history, reports, audit trail, or database.
- **Resource allocation:** displayed recommendation text is a fixed mapping from risk category. `simple_priority_allocation` and `optimized_allocation` are standalone utilities, not connected to the prediction flow. The UI therefore does not allocate beds or staff.
- **Explainability:** no local feature attribution, global model explanation, uncertainty interval, calibration view, model card, or version metadata is returned.
- **Evaluation:** training computes accuracy, precision, recall, F1, and ROC-AUC only. No PR-AUC, sensitivity/specificity reporting, calibration evaluation, subgroup analysis, external validation, or prospective evaluation is implemented.
- **Testing:** no test directory or CI configuration was found. There are manual `__main__` examples in inference/allocation modules, not automated regression tests.
- **Model acquisition:** the current model artifact exists locally, but `.gitignore` excludes `models/*.joblib`; a clean checkout may not include the artifact. No download, checksum, release, or model provisioning procedure is documented.
- **Training workflow:** the training script's `../data/...` and `../models/...` constants are relative to the process working directory, rather than the script location. From the project root, both resolve outside the repository and do not exist.
- **Notebook portability:** the EDA notebook includes a machine-specific absolute Windows CSV path; notebook workflows also rely on their current working directory for relative paths.
- **Operational health:** `/health` is a liveness response and does not check model availability. Since model loading is lazy, the app may report healthy while the first prediction fails because the artifact is missing or incompatible.

## 5. Detailed technical and security findings

Severity terms here describe project/demo impact, not a clinical risk classification.

| ID | Severity | Finding and evidence | Impact / status |
|---|---|---|---|
| F1 | High | Training paths are relative to the caller's working directory: [`src/train_model.py`](./src/train_model.py) defines `DATA_PATH` and `MODEL_OUTPUT_PATH` near lines 27–28. From the project root, both resolve into sibling `data`/`models` directories that do not exist. | Verified path defect; the documented-style command `python src/train_model.py` cannot find the included CSV and would write the artifact to the wrong location. |
| F2 | High | Model outputs are called “predicted probability” in [`src/predict.py`](./src/predict.py) and [`frontend/gradio_app.py`](./frontend/gradio_app.py), but no calibration process or calibration metrics are present. Training balances the classes with SMOTE, which changes the training class prevalence. | Verified methodological gap. Do not treat displayed values as calibrated population/individual stroke probabilities or use them for clinical decisions. |
| F3 | High | Fixed probability cutoffs and static action text are in `classify` and `RISK_CONFIG` in [`frontend/gradio_app.py`](./frontend/gradio_app.py); the API independently repeats the cutoffs in [`app/routes/prediction.py`](./app/routes/prediction.py). “Immediate clinical attention” and “ICU assessment” are not based on a validated care pathway. | Verified behavior; misleading if interpreted as triage/resource allocation. Threshold and recommendation logic needs qualified review and appropriate evidence, or should be clearly labeled illustrative. |
| F4 | High | The saved notebook output in [`notebooks/03_model_training.ipynb`](./notebooks/03_model_training.ipynb), code cell 4, reports accuracy 0.8708, precision 0.1466, recall 0.34, F1 0.2048, ROC-AUC 0.7734. It represents one stored random holdout, not a rerun in this audit. | Verified saved output, not independently reproduced. Low recall and precision, no PR-AUC/calibration/external validation; 87% accuracy is especially uninformative for a target with 4.87% positives. |
| F5 | High | The only included dataset has 12 fields (`id`, demographics, comorbidities, glucose, BMI, smoking, and `stroke`); no ECG fields/waveforms. See [`data/raw/healthcare-dataset-stroke-data.csv`](./data/raw/healthcare-dataset-stroke-data.csv) and preprocessing/training code. | Verified: ECG cannot influence the current model. New fields would either be ignored by the saved feature order or cause a schema/model mismatch; adding them is not a valid integration. |
| F6 | Medium | [`src/data_processing.py`](./src/data_processing.py) imputes BMI and label-encodes categories before the split in [`src/train_model.py`](./src/train_model.py). SMOTE then operates on integer-coded nominal categories. | Verified methodological issues: imputation/encoder fitting should be train-only; vanilla SMOTE can synthesize fractional category codes that do not correspond to valid categories. Revisit with a fitted pipeline and a categorical-aware strategy/baseline. |
| F7 | Medium | [`app/schemas.py`](./app/schemas.py) types inputs as unconstrained `str`, `float`, and `int`; no ranges or categorical enums are declared. Gradio has UI bounds for some numeric values, but API clients can bypass them. Inference can fail on unseen category labels. | Verified validation gap. Add validated enums/units and domain/range rules before inference; preserve unknown/missing values explicitly rather than silently coercing them. |
| F8 | Medium | [`frontend/gradio_app.py`](./frontend/gradio_app.py) interpolates user/form values in HTML around lines 116–159 and interpolates `str(e)` in its broad exception handler near line 166. | Potential reflected HTML injection if crafted request values or exception text reach Gradio's HTML renderer. Escape all dynamic text and do not send raw exception details to the browser. Exceptions should be logged safely with a correlation ID. |
| F9 | Medium | API and Gradio bind to `0.0.0.0`; there is no authentication or authorization in the routes/app. Compose publishes API and frontend ports on the host. | Verified; acceptable only for a controlled local demo. Do not expose this service to an untrusted network or use real identifiable clinical data without access control, transport protection, privacy review, and operational safeguards. |
| F10 | Medium | `.gitignore` excludes `models/*.joblib`, but inference requires that artifact and no provisioning instructions exist. `src/predict.py` loads it with `joblib.load`. | Fresh-checkout/release risk; not confirmed as a failure because this workspace does contain the file and no Git metadata was available. Treat serialized artifacts as trusted executable inputs and pin/checksum/version them. |
| F11 | Medium | `optimized_allocation` in [`src/allocation.py`](./src/allocation.py) does not validate resource inputs or check the solver status before reading solution values; variables are keyed by `patient_id`. | Not in the app flow, but risky if wired in: duplicate IDs collide, invalid resources and infeasible/error solver outcomes are not handled explicitly. Add tests and validation before integration. |
| F12 | Low | [`requirements.txt`](./requirements.txt) uses unpinned top-level dependencies; Dockerfiles run as root and do not define health checks. `health_check` does not test model readiness. | Reproducibility and operational hardening gaps; lower priority than making the model and prediction path demonstrably work. |

### API, data, and reliability notes

- No SQL layer exists, so SQL injection and database migration/relationship risks do not apply to the current implementation.
- No file upload exists, so upload processing is not currently an attack surface.
- No request-body logging of patient features was found in the reviewed route; the prediction endpoint itself does not persist inputs.
- No CORS middleware is configured. This is not a finding by itself; browser-based cross-origin access is not enabled by default.
- Debug behavior depends on environment settings. Do not use the development configuration as a public deployment.
- The current model artifact's internal metadata/compatibility was not loaded or inspected as executable pickle data during this audit.

## 6. ECG integration feasibility and recommended architecture

### Clinical and data fit

The implemented target is the dataset's binary `stroke` label, using age, sex, hypertension, heart disease, marital/work/residence fields, glucose, BMI, and smoking status. No prediction horizon or intended clinical setting is specified. The system currently has no ECG data and the supplied data has no ECG measurements or waveforms.

An ECG can reveal cardiac rhythm findings such as atrial fibrillation that may be relevant to ischemic/cardioembolic stroke risk. Heart rate, PR/QRS/QT/QTc measurements alone do not establish stroke risk, stroke subtype, or a clinical diagnosis. A machine-generated ECG interpretation is also not interchangeable with clinician-reviewed interpretation. The current dataset gives no evidence that any ECG feature improves its stroke-label prediction.

### Option comparison

| Option | Feasibility now | Data / validation | Explainability and effort |
|---|---|---|---|
| A. Structured feature integration | **Not valid against current model.** Potentially the best first model extension if structured ECG interpretations/features and the defined stroke target are paired per patient. | Requires synchronized, provenance-labeled ECG findings and target/outcome data; retrain and compare against a no-ECG baseline using patient-level splits. | Most explainable and smallest extension. High data/validation effort; do not simply append fields to inference. |
| B. Separate ECG module | Possible only for a clearly scoped ECG task, such as a validated rhythm/AF finding, with a qualified source/model. | Requires ECG-specific labels, device/lead/sampling metadata, quality assessment, and an independent external validation path. Any effect on stroke risk requires a second, validated combination study. | Modular and keeps unsupported ECG-derived information from silently changing the existing score. Medium-to-high integration and validation effort. |
| C. Multimodal model | No evidence currently supports this choice. | Requires paired waveforms/tabular inputs/outcomes at scale, patient-level split discipline, robust signal processing, and external validation. | Highest complexity and least transparent; not justified for the current hackathon evidence. |

**Recommendation:** do not add ECG values to the current score. First define the target (for example, a specific outcome and prediction horizon), then determine whether a legitimate paired cohort is available. If it is, evaluate **Option A** as the first baseline extension, with ECG findings represented explicitly and compared against the existing-feature baseline. If the requirement is ECG interpretation itself, pursue **Option B** as a separate module with an ECG-specific validated task. Do not choose Option C without data and demonstrated incremental benefit.

### Proposed structured ECG record (future, optional)

Keep the ECG record separate from the current `PatientInput` and do not pass it to the existing model:

```text
ECGRecord
  acquired_at: timestamp with timezone (required when a record exists)
  source_type: manual_measurement | device_measurement | clinician_interpretation | validated_algorithm
  source/device/model/version: optional provenance fields appropriate to source_type
  lead_configuration: optional structured value (e.g., 12-lead), not inferred
  signal_quality: source-reported quality/usable/unusable/unknown plus reason
  heart_rate_bpm: optional numeric measurement
  pr_interval_ms: optional numeric measurement
  qrs_duration_ms: optional numeric measurement
  qt_interval_ms: optional numeric measurement
  qtc_interval_ms: optional numeric measurement, with correction method if known
  rhythm_or_interpretation: optional original structured/text interpretation
  waveform_reference: optional secured reference + sampling rate, lead names, duration,
                      units, and acquisition metadata; do not embed unbounded raw data
```

Only collect fields supported by the actual use case and data source. Preserve raw provenance, units, missingness, and acquisition time. Do not map blank values to normal. Validate types, units, device/method compatibility, plausible ranges using a clinically reviewed standard, and cross-field consistency; quarantine low-quality or impossible records for review rather than silently repairing them. Do not establish diagnostic thresholds in application code without clinical input.

### Missing data and result presentation

- Keep ECG explicitly optional until the validated ECG-capable model exists; continue the current-model pathway without ECG and label that result as “existing model only.”
- If a future ECG analysis requires a measurement or usable signal, return a clear missing/unusable-data state and do not produce that analysis.
- Show received values with units, missing fields, provenance, acquisition time, and quality. Separate observations from model outputs.
- Do not display an ECG-adjusted overall risk, diagnosis, confidence, or “abnormal” interpretation until that output is validated for the defined task.

## 7. ECG data and model-training requirements

The present raw dataset has no ECG and cannot support ECG model training. The EDA notebook records a machine-specific file path; the saved training notebook output is not enough to validate an ECG extension.

For a defensible study:

1. Define the outcome and index time first: incident vs. prevalent stroke, stroke subtype if applicable, and a clinically meaningful prediction horizon. Prevent outcome-after-index data from entering features.
2. Identify a legally and ethically usable cohort with ECG linked to the same patient and outcome; record linkage method, ECG acquisition timing, device, units, interpretation source, missingness, and label provenance. A candidate for feasibility investigation is **PhysioNet MIMIC-IV-ECG linked to MIMIC-IV**, subject to its credentialing, data-use requirements, population fit, and verification that the chosen records can be linked to the exact stroke outcome/horizon. It must not be assumed to provide a ready-to-use stroke-risk cohort.
3. Split by patient before fitting imputation, encoding, resampling, or feature selection. Keep the final test cohort untouched. Consider temporal and external-site validation.
4. Compare a simple clinically relevant baseline, current tabular-only baseline (if cohort compatible), structured-ECG-only model, and tabular-plus-ECG model. Measure incremental benefit over tabular-only.
5. Report sensitivity, specificity, precision, recall, F1, ROC-AUC, PR-AUC for imbalance, calibration and uncertainty where justified, and subgroup/missingness robustness. Define operating thresholds with clinical input rather than selecting them from the test set.
6. Report cohort selection, exclusions, label noise, ECG quality failure, data leakage controls, confidence intervals, and limitations. Require external and prospective validation before any clinical deployment claim.

## 8. Testing and evaluation plan

### Existing project checks

- No automated tests or CI workflow were found.
- During this audit, Python syntax compilation passed for all 13 `.py` files in `app`, `config`, `frontend`, and `src`, using in-memory `compile()` without writing bytecode.
- A `TestClient` smoke check returned 200 for `/` and `/health` and 422 for `POST /predict` with an empty body. It did not load the model or test successful inference. The test client emitted an installed Starlette/httpx deprecation warning.
- Training and Docker image builds were not run; training is potentially expensive and the training paths are currently defective.
- The saved notebook metrics were read from notebook output, not rerun or independently verified.

### Tests to add

1. **Schemas/API:** invalid enum, unknown category, negative/out-of-domain age/glucose/BMI, hypertension and heart-disease values outside 0/1, missing fields, nulls, non-finite numbers, oversized/unexpected strings, and valid request/response contract.
2. **Inference:** artifact missing/unreadable/version mismatch; feature order; unseen category; numerical bounds; prediction is finite and within `[0,1]`; known fixture through actual bundle; both API and Gradio use the same mapping.
3. **Preprocessing/training:** train-only imputer/encoder fitting; no target leakage; categorical resampling behavior; reproducible seed; class imbalance metrics; training paths work from project root and another working directory; model output is in the expected artifact location.
4. **Frontend:** empty/loading/error/success states; escaping of all dynamic content and exceptions; exact values/units rendered; no model error details or sensitive information returned to users.
5. **Allocation:** empty input, zero/negative/insufficient beds/hours, duplicate patient IDs, solver failure/infeasibility, ties, and allocated-count/resource constraints.
6. **ECG when designed:** missing optional ECG preserves the tabular-only result; required ECG does not produce a result when absent/poor quality; units/provenance retained; no ECG signal interpreted without supported configuration and quality checks.
7. **Deployment:** artifact present in build/release, model readiness health behavior, Compose config, image startup and successful real prediction request, and exposed ports appropriate to the demonstration.

### Suggested commands

No test/lint/type-check/build scripts are configured. After fixing training paths and adding tests:

```powershell
python -m compileall app config frontend src
pytest -q
python src/train_model.py
docker compose config
docker compose build
```

Run the training/build commands only after confirming the dataset, model artifact, compute/time, and intended output location. Pin dependencies and add a formatter/linter/type-checker only as part of an agreed tooling change; none is currently declared.

## 9. Judge-readiness scores with evidence

Scores rate what is implemented today, not proposed work.

| Category | Score / 10 | Evidence and deductions | What improves it |
|---|---:|---|---|
| Problem relevance and clarity | 5 | Stroke is a meaningful problem and the app labels its educational purpose; target horizon and intended user/workflow are unspecified. | State target, horizon, user, intended use, and boundaries. |
| Functional completeness | 4 | Form, API, model inference path and display exist. Allocation UI is static; no history, model readiness, or robust invalid-input path. | Reproducible inference, strict validation, meaningful end-to-end demo, accurate product claims. |
| Technical architecture | 5 | Separate Gradio, FastAPI, settings, inference, training modules. Single model/helper, duplicated risk thresholds, and unconnected allocation module limit cohesion. | Shared typed contract/threshold config, tested service boundaries, model lifecycle and versioning. |
| AI/ML implementation and validation | 3 | XGBoost, training split, SMOTE, MLflow, and saved metrics exist. Weak saved recall/precision, categorical SMOTE concerns, no calibration/external test; training script path issue. | Reproducible pipeline, stronger baselines, suitable sampling/weighting, calibration, held-out and external evaluation. |
| ECG integration readiness and quality | 0 | No ECG data, schema, pipeline, or model feature. | Paired target-compatible cohort and a separately validated incremental model/module. |
| Explainability and transparency | 2 | Risk score/category and disclaimer are visible. No calibration, feature-level explanation, data provenance, uncertainty, or model version. | Model card, calibrated explanation and provenance, comprehensible limitations. |
| Data integrity and security | 3 | No database/PHI persistence and basic required-field validation. No auth, ranges/enums, escaping, or model artifact provisioning guarantees. | Strict request contracts, HTML escaping, access controls for network use, artifact integrity and privacy review. |
| UI/UX and accessibility | 6 | Clear form/dashboard sections and a disclaimer; current UI is emoji-free. Status is color-dependent, no explicit measurement units on several inputs, weak error state, and static triage-style copy. | Accessible non-color-only status, units/help, keyboard/screen-reader review, realistic loading/error states, clinically reviewed wording. |
| Testing and deployment | 2 | Compose and Dockerfiles exist; syntax and basic API liveness checks pass. No tests/CI, model not exercised in this audit, training paths fail from root, and deployment build was not verified. | Automated checks, corrected paths/artifact acquisition, reproducible image build and actual prediction smoke test. |
| Innovation and demonstration quality | 3 | A working tabular ML demo with UI and API is a useful starting point. ECG and actual resource allocation are absent; no substantiated differentiator. | Demonstrate a verified, explainable improvement over baseline and clearly distinguish prototypes from clinical claims. |

## 10. Prioritized improvement backlog

Effort: S = under a day, M = a few days, L = multi-week/data-dependent. Impact is expected demo/project value, not clinical benefit.

| Priority | Category | Severity | Change | Effort / dependencies | Judge-verifiable outcome |
|---|---|---|---|---|---|
| 1 | Must fix | High | Resolve training data/output paths relative to `__file__`; add a small training smoke test that uses the included data and writes only to an explicit artifact location. | S; decide artifact policy. | Training command works from root and a different current directory. |
| 2 | Must fix | High | Make model artifact reproducible: version/release/download it with checksum, or document a safe approved provisioning step; ensure clean build context includes exactly the expected compatible model. | M; artifact ownership/storage decision. | Clean checkout can build and serve one real prediction, and missing model fails readiness explicitly. |
| 3 | Must fix | High | Remove clinical/triage implication from arbitrary thresholds and canned ICU/resource copy; label outputs as an unvalidated educational classifier score unless/until a clinical operating point is supported. | S-M; wording review. | Judges can see no unsupported claim and the output explains model limitations. |
| 4 | Must fix | Medium | Add API validation for ranges, binary flags, and known categories; escape Gradio HTML and return safe user-facing errors. | S-M. | Invalid inputs are rejected consistently; an HTML payload is rendered as text, not markup. |
| 5 | High impact | High | Rebuild evaluation with train-only preprocessing, valid categorical handling, baseline comparisons, imbalance-appropriate metrics and calibration; establish an untouched test set. | M; compatible data and compute. | Reproducible report includes per-class metrics, PR-AUC, calibration, and model artifact provenance. |
| 6 | High impact | High | Investigate paired ECG/outcome data and define target/horizon. Only then implement structured ECG baseline (Option A) or a separate validated ECG task (Option B). | L; access, clinical/statistical review, paired labels. | A controlled experiment compares tabular-only to ECG-added performance on patient-level held-out data. |
| 7 | Judge differentiator | Medium | Provide evidence-based explanation and model/data provenance (feature importance/SHAP only if technically appropriate, no causal claims). | M; validated model pipeline. | Demonstrate what data were used and what a model explanation does/does not mean. |
| 8 | Judge differentiator | Medium | Either remove “resource allocation” as a feature claim or connect allocation logic to explicit resource inputs, validated constraints, and solver status handling. | M; clinical/operational review if real workflow. | A tested fixture demonstrates a valid allocation satisfying bed/staff constraints. |
| 9 | Polish | Low | Add units, accessible non-color status, consistent feedback/empty/loading states, and mobile/keyboard/screen-reader checks. | S-M. | Live walkthrough is clear without relying on color or implicit units. |
| 10 | Future work | High | External/prospective clinical validation, subgroup and drift monitoring, privacy/security design, and governed clinical review before deployment. | L; clinical partners, legal/ethics and data. | Explicitly out of scope for a hackathon demo; evidence required before real use. |

### Five weaknesses judges are most likely to notice

1. ECG is requested in the pitch but no ECG appears in the dataset, form, or model.
2. Risk score is shown as a probability despite no calibration evidence and weak saved precision/recall.
3. “Resource allocation” is a static recommendation, not the existing allocation optimizer.
4. Training cannot find its CSV from the project root because of relative paths; a fresh checkout may lack the ignored model.
5. No automated test suite or end-to-end inference/deployment evidence.

### Five highest-impact improvements

1. Make model/training artifacts reproducible and prove a real inference end-to-end.
2. Define target and prediction horizon and present the output conservatively.
3. Fix input validation, safe HTML rendering, and user-facing error behavior.
4. Re-evaluate the model with train-only preprocessing, categorical-safe imbalance handling, appropriate metrics, and calibration.
5. Treat ECG as a data/research requirement: obtain paired observations and demonstrate incremental value before integrating it.

## 11. Proposed implementation sequence

1. Lock down demo scope: educational prototype, target/horizon, and which claims are removed or explicitly qualified.
2. Correct path and model-artifact provisioning; add startup/readiness checks and an actual successful prediction smoke test.
3. Add schema/domain validation and safe, accessible UI/error handling.
4. Create a versioned, reproducible ML evaluation pipeline with untouched patient-level test data and a model card; address calibration and model limitations.
5. Separately investigate ECG cohort availability and clinical relevance. Do not block the existing no-ECG flow.
6. If data support it, implement the simplest structured ECG baseline and compare it with tabular-only. Keep waveform modeling as a separate, later project unless a validated labeled signal dataset and expertise are available.
7. Only integrate resource allocation if its inputs, objective, solver failure handling, and safe use case are explicit; otherwise rename/remove the claim.
8. Add automated tests, a short judge walkthrough, and documented limitations after the behavior stabilizes.

## 12. Demonstration plan and likely judge questions

### Minimum viable demonstration

1. Start the app from a clean, reproducible checkout and show artifact/readiness status.
2. Submit a documented sample patient through the UI and the API; show both reach the same model and return a finite score/category.
3. Demonstrate validation with a missing or invalid field and show a safe error state.
4. Show the model version, training/evaluation summary, test split methodology, and disclaimer. Explicitly say the score is not a diagnosis or calibrated clinical risk unless calibration evidence has been established.
5. For ECG, show the architecture/data-gap decision and test plan, not a fabricated ECG prediction. State that the current model uses no ECG.
6. If claiming resource allocation, demonstrate the actual optimizer on synthetic, clearly labeled data and show constraints/status; otherwise present only as a future module.

### Likely questions and evidence to prepare

- **“How does ECG change the result?”** It does not in the current system. Show the feature list and absence of ECG data. Present the paired-data plan and do not claim measured benefit.
- **“What does 40% mean, and how accurate is it?”** Explain raw classifier score vs calibrated probability; cite a reproducible held-out report with prevalence, confusion matrix, PR-AUC, calibration, and uncertainty. The saved notebook metrics are not sufficient for a clinical claim.
- **“Where is this data from, and is it safe to use?”** Provide dataset provenance/license and clarify no patient data are persisted; do not imply de-identification/security controls not verified.
- **“Does this actually allocate hospital beds?”** Not currently. The UI provides canned category text; the optimizer is not wired into the flow.
- **“Can the API be deployed?”** Show successful clean build and a real `/predict` request only after artifact distribution, path, readiness, and network/access controls are verified.
- **“How do you prevent leakage?”** Explain patient-level split before preprocessing/resampling and show the pipeline code and test. Current code fits preprocessing before splitting and uses a single random split.

## 13. Limitations and clinical validation requirements

- This review verifies code structure and saved notebook output; it does not independently retrain/evaluate the model, load the serialized model artifact, run a prediction using that artifact, run a Docker build, or validate clinical performance.
- The actual deployment model's bundle schema, version compatibility, provenance, and training correspondence remain unverified.
- No patient records, database, authentication, deployment telemetry, real clinical workflow, or ECG data are implemented.
- Dataset column/statistic checks establish schema and class imbalance only; they do not establish representativeness, outcome quality, calibration, or generalizability.
- Thresholds, care recommendations, and ECG interpretation require qualified clinical input and appropriate evidence. No output should be used for diagnosis, triage, or treatment.
- Any real-world clinical use would require dataset rights/governance, privacy and security controls, external/prospective validation, subgroup evaluation, human factors review, and applicable regulatory/clinical governance review.

## 14. Validation record

- **Passed:** syntax compilation of 13 project Python source files without writing bytecode.
- **Passed:** API smoke checks: root 200, health 200, empty prediction request 422.
- **Not run:** Docker Compose build, full model inference from the serialized artifact, model retraining, lint/type-check commands, or a full test suite. No project test/lint/type-check configuration was found.
- **Warnings:** API smoke test emitted a Starlette/httpx test-client deprecation warning in the installed environment.
- **Read-only constraints:** no application files, datasets, model artifacts, or environment files were edited; environment-file values were not printed.

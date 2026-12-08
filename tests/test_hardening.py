import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from app.main import app
from src.ecg import (
    ECGValidationError,
    MEASUREMENT_LIMITS,
    summarize_waveform_csv,
    validate_measurements,
)
from src import predict as prediction_module
from src.train_model import (
    DATA_PATH,
    MODEL_OUTPUT_PATH,
    main,
    prepare_training_data,
    validate_training_target,
)


VALID_PATIENT = {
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


class PredictionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    @patch("app.routes.prediction.predict_risk", return_value=0.42)
    def test_valid_prediction_response(self, predict_risk):
        response = self.client.post("/predict", json=VALID_PATIENT)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"risk_score": 0.42, "risk_level": "Medium"},
        )
        predict_risk.assert_called_once()

    @patch("app.routes.prediction.predict_risk")
    def test_invalid_inputs_are_rejected_before_inference(self, predict_risk):
        invalid_payloads = []
        for field, value in (
            ("gender", "unseen"),
            ("ever_married", "maybe"),
            ("work_type", "unseen"),
            ("Residence_type", "unknown"),
            ("smoking_status", "vaping"),
            ("age", 121),
            ("age", -1),
            ("avg_glucose_level", 1001),
            ("bmi", 101),
            ("hypertension", 2),
            ("heart_disease", True),
        ):
            payload = VALID_PATIENT.copy()
            payload[field] = value
            invalid_payloads.append(payload)

        extra_field = VALID_PATIENT | {"unexpected": "value"}
        invalid_payloads.extend((extra_field, {}))

        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 422)

        predict_risk.assert_not_called()

    def test_api_rejects_non_finite_json_values_with_422(self):
        for non_finite_payload in (
            '{"gender":"Male","age":NaN,"hypertension":0,"heart_disease":0,'
            '"ever_married":"No","work_type":"Private","Residence_type":"Urban",'
            '"avg_glucose_level":100,"bmi":25,"smoking_status":"Unknown"}',
            '{"gender":"Male","age":67,"hypertension":0,"heart_disease":0,'
            '"ever_married":"No","work_type":"Private","Residence_type":"Urban",'
            '"avg_glucose_level":Infinity,"bmi":25,"smoking_status":"Unknown"}',
        ):
            with self.subTest(payload=non_finite_payload):
                response = self.client.post(
                    "/predict",
                    content=non_finite_payload,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(response.status_code, 422)

    @patch(
        "app.routes.prediction.predict_risk",
        side_effect=FileNotFoundError("internal model path"),
    )
    def test_missing_model_returns_safe_service_error(self, _predict_risk):
        with self.assertLogs("app.routes.prediction", level="ERROR"):
            response = self.client.post("/predict", json=VALID_PATIENT)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"detail": "Prediction service is temporarily unavailable."},
        )
        self.assertNotIn("internal model path", response.text)

    @patch(
        "app.routes.prediction.predict_risk",
        side_effect=ValueError("private inference detail"),
    )
    def test_inference_failure_returns_safe_service_error(self, _predict_risk):
        with self.assertLogs("app.routes.prediction", level="ERROR"):
            response = self.client.post("/predict", json=VALID_PATIENT)

        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private inference detail", response.text)

    @patch("app.routes.prediction.predict_risk")
    def test_ecg_endpoint_reports_optional_missing_values_without_model_call(
        self, predict_risk
    ):
        response = self.client.post(
            "/ecg/summary",
            json={"heart_rate_bpm": 72.0},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "experimental_measurement_summary")
        self.assertIsNone(body["clinical_interpretation"])
        self.assertEqual(body["measurements"]["measurements"]["heart_rate_bpm"], 72.0)
        self.assertIn("qrs_duration_ms", body["measurements"]["missing"])
        self.assertIsNone(body["waveform"])
        predict_risk.assert_not_called()

    def test_ecg_endpoint_rejects_invalid_values_and_extra_fields(self):
        for payload in (
            {"heart_rate_bpm": 0},
            {"heart_rate_bpm": 301},
            {"heart_rate_bpm": "72"},
            {"unknown_measurement": 72},
        ):
            with self.subTest(payload=payload):
                response = self.client.post("/ecg/summary", json=payload)
                self.assertEqual(response.status_code, 422)

        for non_finite_json in (
            '{"heart_rate_bpm": NaN}',
            '{"heart_rate_bpm": Infinity}',
        ):
            with self.subTest(payload=non_finite_json):
                response = self.client.post(
                    "/ecg/summary",
                    content=non_finite_json,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(response.status_code, 422)

class GradioErrorStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from frontend import gradio_app

        cls.gradio_app = gradio_app

    @classmethod
    def tearDownClass(cls):
        cls.gradio_app.demo.close()

    @patch(
        "frontend.gradio_app.predict_risk",
        side_effect=RuntimeError("private implementation detail"),
    )
    def test_prediction_error_does_not_expose_exception(self, _predict_risk):
        with self.assertLogs("frontend.gradio_app", level="ERROR"):
            outputs = self.gradio_app.run_prediction(
                "Male", 67, "No", "Yes", "Yes", "Private", "Urban",
                228.69, 36.6, "formerly smoked",
            )

        self.assertEqual(len(outputs), 3)
        self.assertIn("Prediction Unavailable", outputs[0])
        self.assertNotIn("private implementation detail", "\n".join(outputs))

    @patch("frontend.gradio_app.predict_risk")
    def test_invalid_ui_prediction_input_is_rejected_before_inference(self, predict_risk):
        invalid_inputs = (
            ("Male", 121, "No", "Yes", "Yes", "Private", "Urban",
             228.69, 36.6, "formerly smoked"),
            ("Male", 67, "Unknown", "Yes", "Yes", "Private", "Urban",
             228.69, 36.6, "formerly smoked"),
            ("Male", 67, "No", "Yes", "Yes", "Private", "Urban",
             1001, 36.6, "formerly smoked"),
            ("Male", 67, "No", "Yes", "Yes", "Private", "Urban",
             228.69, 101, "formerly smoked"),
        )
        for inputs in invalid_inputs:
            with self.subTest(inputs=inputs):
                outputs = self.gradio_app.run_prediction(*inputs)
                self.assertIn("Input needs attention", outputs[0])
        predict_risk.assert_not_called()

    @patch("frontend.gradio_app.predict_risk", return_value=0.8)
    def test_score_is_presented_as_uncalibrated_and_recommendation_is_illustrative(
        self, _predict_risk
    ):
        outputs = self.gradio_app.run_prediction(
            "Male", 67, "No", "Yes", "Yes", "Private", "Urban",
            228.69, 36.6, "formerly smoked",
        )

        self.assertIn("0.800", outputs[0])
        self.assertIn("Uncalibrated model score", outputs[0])
        self.assertIn("Illustrative Score Context", outputs[1])
        self.assertNotIn("ICU", outputs[1])
        self.assertNotIn("hospital", outputs[1].lower())

    @patch("frontend.gradio_app.predict_risk")
    def test_ecg_ui_summarizes_measurements_without_calling_stroke_model(
        self, predict_risk
    ):
        result = self.gradio_app.run_ecg_summary(
            72, None, 90, None, None, None, None, None
        )

        self.assertIn("Experimental ECG input summary", result)
        self.assertIn("72 bpm", result)
        self.assertIn("Not provided", result)
        self.assertIn("do not affect the stroke classifier score", result)
        predict_risk.assert_not_called()

    @patch("frontend.gradio_app.predict_risk")
    def test_ecg_ui_summarizes_uploaded_csv_without_model_call(self, predict_risk):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "signal.csv"
            path.write_text(
                "time_s,lead_ii\n0,0.1\n0.01,0.2\n",
                encoding="utf-8",
            )
            result = self.gradio_app.run_ecg_summary(
                None, None, None, None, None, None, str(path), 100
            )

        self.assertIn("2 samples", result)
        self.assertIn("lead_ii", result)
        self.assertIn("0.01 seconds", result)
        predict_risk.assert_not_called()

    def test_ecg_ui_escapes_validation_errors(self):
        result = self.gradio_app.run_ecg_summary(
            "<script>", None, None, None, None, None, None, None
        )

        self.assertIn("must be a numeric value", result)
        self.assertNotIn("<script>", result)


class TrainingGuardTests(unittest.TestCase):
    def test_training_paths_are_project_relative_and_dataset_exists(self):
        self.assertTrue(DATA_PATH.is_absolute())
        self.assertTrue(DATA_PATH.is_file())
        self.assertTrue(MODEL_OUTPUT_PATH.is_absolute())

    def test_training_rejects_single_class_or_insufficient_labels(self):
        with self.assertRaisesRegex(ValueError, "exactly two"):
            validate_training_target(pd.Series([0, 0, 0]))

        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_training_target(pd.Series([0, 0, 1]))

        with self.assertRaisesRegex(ValueError, "missing labels"):
            validate_training_target(pd.Series([0, 1, None]))

    def test_training_preprocessing_uses_training_rows_only(self):
        labels = pd.Series([0, 1] * 10)
        train_indices, test_indices = train_test_split(
            list(range(len(labels))),
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )
        bmi_values = [float(index + 20) for index in range(len(labels))]
        missing_test_index = test_indices[0]
        bmi_values[missing_test_index] = float("nan")
        bmi_values[test_indices[1]] = 10000.0
        frame = pd.DataFrame(
            {
                "id": range(len(labels)),
                "stroke": labels,
                "age": range(20, 40),
                "bmi": bmi_values,
                "gender": ["Female", "Male"] * 10,
            }
        )
        expected_training_mean = pd.Series(bmi_values, index=range(20)).loc[
            train_indices
        ].mean()

        X_train, X_test, _, _, encoders, feature_order = prepare_training_data(frame)

        self.assertAlmostEqual(X_test.loc[missing_test_index, "bmi"], expected_training_mean)
        self.assertEqual(set(encoders["gender"].classes_), {"Female", "Male"})
        self.assertEqual(feature_order, list(X_train.columns))
        self.assertNotIn("id", feature_order)
        self.assertEqual(
            X_train.select_dtypes(exclude=["number", "bool"]).columns.tolist(),
            [],
        )
        self.assertEqual(
            X_test.select_dtypes(exclude=["number", "bool"]).columns.tolist(),
            [],
        )

    def test_training_refuses_to_overwrite_an_existing_artifact(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "existing.joblib"
            artifact_path.write_bytes(b"preserve this file")

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                main(artifact_path)

            self.assertEqual(artifact_path.read_bytes(), b"preserve this file")


class ECGValidationTests(unittest.TestCase):
    def test_measurement_limits_and_missing_values_are_explicit(self):
        result = validate_measurements(
            {
                "heart_rate_bpm": 72,
                "pr_interval_ms": None,
                "qrs_duration_ms": 90,
            }
        )

        self.assertEqual(result["measurements"]["heart_rate_bpm"], 72)
        self.assertIn("pr_interval_ms", result["missing"])
        self.assertNotIn("pr_interval_ms", result["measurements"])
        self.assertEqual(len(validate_measurements({})["missing"]), 6)
        for field_name, (minimum, maximum) in MEASUREMENT_LIMITS.items():
            with self.subTest(field_name=field_name):
                self.assertEqual(
                    validate_measurements({field_name: minimum})["measurements"][field_name],
                    minimum,
                )
                self.assertEqual(
                    validate_measurements({field_name: maximum})["measurements"][field_name],
                    maximum,
                )

    def test_measurements_reject_non_numeric_non_finite_and_out_of_range(self):
        for value in (True, "72", float("nan"), float("inf"), float("-inf"), 0, 301):
            with self.subTest(value=value):
                with self.assertRaises(ECGValidationError):
                    validate_measurements({"heart_rate_bpm": value})

    def test_waveform_csv_is_summarized_and_sampling_rate_is_checked(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "signal.csv"
            path.write_text(
                "time_s,lead_ii\n0,0.1\n0.01,0.2\n0.02,-0.1\n",
                encoding="utf-8",
            )
            summary = summarize_waveform_csv(path, 100)

            self.assertEqual(summary["sample_count"], 3)
            self.assertEqual(summary["lead_names"], ["lead_ii"])
            self.assertAlmostEqual(summary["duration_seconds"], 0.02)
            self.assertAlmostEqual(
                summary["lead_summaries"]["lead_ii"]["mean_mV"], 0.2 / 3
            )

            with self.assertRaisesRegex(ECGValidationError, "spacing"):
                summarize_waveform_csv(path, 200)

    def test_waveform_csv_rejects_bad_schema_values_and_extension(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "signal.csv"
            invalid_files = (
                "",
                "time_s,lead_ii\n0,0.1\n",
                "time_s,lead_ii\n0,0.1\n0.01,NaN\n",
                "time_s,lead_ii\n0,0.1\n0.01,51\n",
                "timestamp,lead_ii\n0,0.1\n0.01,0.2\n",
                "time_s,lead_ii,lead_ii\n0,0.1,0.2\n0.01,0.2,0.3\n",
                "time_s,lead_ii\n0,0.1\n0,0.2\n",
                "time_s,lead_ii\n0,0.1\n0.01,\n",
            )
            for content in invalid_files:
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content):
                    with self.assertRaises(ECGValidationError):
                        summarize_waveform_csv(path, 100)

            wrong_extension = Path(temp_dir) / "signal.txt"
            wrong_extension.write_text("time_s,lead_ii\n0,0.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ECGValidationError, r"\.csv"):
                summarize_waveform_csv(wrong_extension, 100)

            with self.assertRaisesRegex(ECGValidationError, "frequency"):
                summarize_waveform_csv(path, 25)

            oversized_path = Path(temp_dir) / "oversized.csv"
            oversized_path.write_bytes(b"x" * (5 * 1024 * 1024 + 1))
            with self.assertRaisesRegex(ECGValidationError, "5 MB"):
                summarize_waveform_csv(oversized_path, 100)


class InferenceOutputTests(unittest.TestCase):
    def test_invalid_model_outputs_are_rejected(self):
        for score in (float("nan"), float("inf"), -0.1, 1.1):
            class FakeModel:
                def predict_proba(self, _features):
                    return [[1 - score, score]]

            bundle = {
                "model": FakeModel(),
                "encoders": {},
                "feature_order": ["age"],
            }
            with self.subTest(score=score):
                with patch.object(prediction_module, "_get_bundle", return_value=bundle):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        prediction_module.predict_risk({"age": 40})


if __name__ == "__main__":
    unittest.main()

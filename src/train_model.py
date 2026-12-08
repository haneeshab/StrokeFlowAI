"""
train_model.py
----------------
Trains an XGBoost model on the stroke dataset, handles class imbalance
with class weighting, logs the run with MLflow, and saves a new model artifact.

Run this file directly:
    python src/train_model.py --output models/stroke_model_candidate.joblib
"""

import argparse
import math
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

if __package__:
    from .data_processing import load_data
else:
    from data_processing import load_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "stroke_model.joblib"


def validate_training_target(target):
    if target.isna().any():
        raise ValueError("Training target contains missing labels.")

    class_counts = target.value_counts()
    if len(class_counts) != 2:
        raise ValueError("Training requires exactly two target classes.")
    if set(class_counts.index) != {0, 1}:
        raise ValueError("Training target labels must be 0 and 1.")
    if class_counts.min() < 2:
        raise ValueError("Each target class needs at least two rows for stratified training.")


def prepare_training_data(df):
    features = df.copy()
    if "id" in features.columns:
        features = features.drop(columns=["id"])
    if "stroke" not in features.columns:
        raise ValueError("Training dataset is missing the 'stroke' target.")

    target = features.pop("stroke")
    validate_training_target(target)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            features, target, test_size=0.2, random_state=42, stratify=target
        )
    except ValueError as exc:
        raise ValueError(
            "The dataset is too small for a stratified train/test split."
        ) from exc

    if "bmi" in X_train.columns:
        bmi_mean = X_train["bmi"].mean()
        if not math.isfinite(float(bmi_mean)):
            raise ValueError("Training BMI values are all missing or invalid.")
        X_train.loc[:, "bmi"] = X_train["bmi"].fillna(bmi_mean)
        X_test.loc[:, "bmi"] = X_test["bmi"].fillna(bmi_mean)

    encoders = {}
    for column in X_train.select_dtypes(include="object").columns:
        if X_train[column].isna().any() or X_test[column].isna().any():
            raise ValueError(f"Categorical feature '{column}' contains missing values.")

        encoder = LabelEncoder()
        train_values = X_train[column]
        test_values = X_test[column]
        encoder.fit(train_values)

        unseen_values = set(test_values.unique()) - set(encoder.classes_)
        if unseen_values:
            raise ValueError(
                f"Test split contains unseen values for feature '{column}'."
            )

        X_train[column] = encoder.transform(train_values)
        X_test[column] = encoder.transform(test_values)
        encoders[column] = encoder

    if y_test.nunique() != 2:
        raise ValueError("The test split must contain both target classes.")

    return X_train, X_test, y_train, y_test, encoders, X_train.columns.tolist()


def main(model_output_path: Path = MODEL_OUTPUT_PATH):
    model_output_path = Path(model_output_path)
    if not model_output_path.is_absolute():
        model_output_path = PROJECT_ROOT / model_output_path
    if model_output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model artifact: {model_output_path}"
        )
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    # 1. Load the raw dataset. Split before fitting any feature preprocessing.
    df = load_data(DATA_PATH)

    # 2. Fit imputers and encoders only against training rows.
    X_train, X_test, y_train, y_test, encoders, feature_order = (
        prepare_training_data(df)
    )
    train_class_counts = y_train.value_counts()
    scale_pos_weight = train_class_counts[0] / train_class_counts[1]
    print(f"Training class counts: {train_class_counts.to_dict()}")
    print(
        "Evaluation limitation: this dataset has no event timestamps; "
        "the reported holdout is stratified and random, not chronological."
    )

    # 3. Train model, tracked with MLflow
    mlflow.set_experiment("stroke-prediction")

    with mlflow.start_run():
        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=42,
            scale_pos_weight=scale_pos_weight,
        )
        model.fit(X_train, y_train)

        # Evaluate several metrics; accuracy alone is misleading for this dataset.
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "auc": roc_auc_score(y_test, y_proba),
        }

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")
            mlflow.log_metric(name, value)

        mlflow.log_params(model.get_params())
        mlflow.sklearn.log_model(model, "model")

        # 7. Save model + encoders + feature order together
        # (all three are needed at prediction time, so bundle them)
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "encoders": encoders,
                "feature_order": feature_order,
            },
            model_output_path,
        )
        print(f"Model saved to {model_output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the StrokeFlow classifier.")
    parser.add_argument(
        "--output",
        type=Path,
        default=MODEL_OUTPUT_PATH,
        help="New model artifact path. Existing artifacts are never overwritten.",
    )
    main(parser.parse_args().output)

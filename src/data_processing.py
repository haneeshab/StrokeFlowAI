"""
data_processing.py
-------------------
Reusable functions for loading and cleaning the stroke dataset.

Usage:
    from data_processing import load_data, clean_data, encode_features

    df = load_data("data/raw/healthcare-dataset-stroke-data.csv")
    df = clean_data(df)
    X, y, encoders = encode_features(df)
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV file into a DataFrame."""
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw stroke dataset:
    - drop the 'id' column (not useful for prediction)
    - fill missing bmi values with the column mean
    """
    df = df.copy()

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    if "bmi" in df.columns:
        df["bmi"] = df["bmi"].fillna(df["bmi"].mean())

    return df


def encode_features(df: pd.DataFrame, target_col: str = "stroke"):
    """
    Encode categorical text columns into numbers.
    Returns X (features), y (target), and a dict of fitted encoders
    (so the same encoding can be reused later on new patient data).
    """
    df = df.copy()
    encoders = {}

    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    y = df[target_col]
    X = df.drop(columns=[target_col])

    return X, y, encoders


def encode_new_patient(patient_dict: dict, encoders: dict, feature_order: list) -> list:
    """
    Encode a single new patient's data (e.g. from an API request)
    using the SAME encoders fitted on training data.
    Returns a list of values in the correct column order for the model.
    """
    row = patient_dict.copy()

    for col, le in encoders.items():
        if col in row:
            row[col] = le.transform([row[col]])[0]

    return [row[feat] for feat in feature_order]

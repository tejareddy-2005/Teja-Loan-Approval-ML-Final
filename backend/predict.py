"""
predict.py
==========
Loads the trained preprocessor + model once (module import time) and
exposes a single `predict()` function used by the API layer.
"""

import os
import logging
import pandas as pd
import joblib

logger = logging.getLogger("loan_api.predict")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "preprocessor.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "metadata.pkl")

# Column order the ColumnTransformer expects. Must match notebooks/train_model.py
NUM_COLS = ["Applicant_Income", "Coapplicant_Income", "Credit_Score", "DTI_Ratio", "Savings"]
OHE_COLS = ["Property_Area", "Employment_Status", "Loan_Purpose", "Employer_Category"]
BINARY_COLS = ["Gender", "Marital_Status", "Education_Level"]

_model = None
_preprocessor = None
_metadata = None


class ModelNotLoadedError(Exception):
    """Raised when the model/preprocessor artifacts could not be loaded."""


def load_artifacts():
    """Loads model + preprocessor into module-level singletons (called once)."""
    global _model, _preprocessor, _metadata
    try:
        _preprocessor = joblib.load(PREPROCESSOR_PATH)
        _model = joblib.load(MODEL_PATH)
        _metadata = joblib.load(METADATA_PATH) if os.path.exists(METADATA_PATH) else {}
        logger.info("Model and preprocessor loaded successfully.")
    except FileNotFoundError as exc:
        logger.error("Could not find model artifacts: %s", exc)
        raise ModelNotLoadedError(
            "model.pkl / preprocessor.pkl not found. Run notebooks/train_model.py first."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error loading model artifacts")
        raise ModelNotLoadedError(str(exc)) from exc


def is_ready() -> bool:
    return _model is not None and _preprocessor is not None


def get_metadata() -> dict:
    return _metadata or {}


def _to_feature_frame(payload: dict) -> pd.DataFrame:
    """Maps the API's snake_case request payload into the exact column
    names / encodings the training pipeline used."""
    row = {
        "Applicant_Income": payload["applicant_income"],
        "Coapplicant_Income": payload["coapplicant_income"],
        "Credit_Score": payload["credit_score"],
        "DTI_Ratio": payload["dti_ratio"],
        "Savings": payload["savings"],
        "Property_Area": payload["property_area"],
        "Employment_Status": payload["employment_status"],
        "Loan_Purpose": payload["loan_purpose"],
        "Employer_Category": payload["employer_category"],
        "Gender": 1 if payload["gender"] == "Male" else 0,
        "Marital_Status": 1 if payload["marital_status"] == "Married" else 0,
        "Education_Level": 1 if payload["education_level"] == "Graduate" else 0,
    }
    return pd.DataFrame([row], columns=NUM_COLS + OHE_COLS + BINARY_COLS)


def risk_band(probability: float) -> str:
    if probability >= 0.75:
        return "Low"
    if probability >= 0.45:
        return "Medium"
    return "High"


def predict(payload: dict) -> dict:
    """Runs the full preprocess -> predict pipeline for a single applicant.

    Args:
        payload: dict matching schemas.LoanApplicationRequest field names.

    Returns:
        dict with keys: prediction (str), probability (float), risk_level (str)
    """
    if not is_ready():
        raise ModelNotLoadedError("Model is not loaded.")

    features = _to_feature_frame(payload)
    transformed = _preprocessor.transform(features)
    proba_approved = float(_model.predict_proba(transformed)[0][1])
    prediction = "Approved" if proba_approved >= 0.5 else "Rejected"

    return {
        "prediction": prediction,
        "probability": round(proba_approved, 4),
        "risk_level": risk_band(proba_approved),
    }

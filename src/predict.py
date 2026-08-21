from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
from sklearn.pipeline import Pipeline
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODEL_PIPELINE_PATH
from src.feature_engineering import engineer_features
from src.train import load_pipeline

logger = logging.getLogger(__name__)
LABEL_MAP = {1: "Good Credit Risk", 0: "Bad Credit Risk"}


def predict_single(applicant, pipeline=None, pipeline_path=MODEL_PIPELINE_PATH):
    """Predict credit risk for a single applicant dict.
    DISCLAIMER: Educational model only - NOT a real credit decision.
    Returns (predicted_class: int, probability: float).
    """
    if pipeline is None:
        pipeline = load_pipeline(pipeline_path)
    df = pd.DataFrame([applicant])
    df = engineer_features(df)
    predicted_class = int(pipeline.predict(df)[0])
    probability = (
        float(pipeline.predict_proba(df)[0][1])
        if hasattr(pipeline, "predict_proba")
        else float("nan")
    )
    return predicted_class, probability


def predict_batch(X, pipeline=None, pipeline_path=MODEL_PIPELINE_PATH):
    """Predict credit risk for a DataFrame of applicants."""
    if pipeline is None:
        pipeline = load_pipeline(pipeline_path)
    X_eng = engineer_features(X)
    predicted_classes = pipeline.predict(X_eng)
    results = pd.DataFrame({"predicted_class": predicted_classes})
    results["label"] = results["predicted_class"].map(LABEL_MAP)
    if hasattr(pipeline, "predict_proba"):
        results["probability_good_risk"] = pipeline.predict_proba(X_eng)[:, 1].round(4)
    return results


def format_prediction_output(predicted_class, probability, applicant=None):
    """Format a human-readable prediction result string."""
    label = LABEL_MAP.get(predicted_class, "Unknown")
    lines = [
        "",
        "=" * 55,
        "  CreditGuard ML  -  Educational Prediction Result",
        "=" * 55,
        "  Predicted Class : " + label,
        "  Class Code      : " + str(predicted_class) + "  (1=Good, 0=Bad)",
    ]
    if not np.isnan(probability):
        lines.append("  Probability     : {:.2%} (Good Risk)".format(probability))
    lines += [
        "-" * 55,
        "  DISCLAIMER: Educational model prediction only.",
        "  NOT a real credit decision.",
        "=" * 55,
        "",
    ]
    return "\n".join(lines)


DEFAULT_SAMPLE_APPLICANT = {
    "checking_account_status": "0-200 DM",
    "duration_months": 24,
    "credit_history": "existing credits paid back duly till now",
    "purpose": "car (new)",
    "credit_amount": 4500,
    "savings_account": "< 100 DM",
    "employment_since": "1-4 years",
    "installment_rate": 3,
    "personal_status_sex": "male: single",
    "other_debtors": "none",
    "present_residence_since": 3,
    "property": "real estate",
    "age": 32,
    "other_installment_plans": "none",
    "housing": "own",
    "num_existing_credits": 1,
    "job": "skilled employee / official",
    "num_dependents": 1,
    "telephone": "none",
    "foreign_worker": "yes",
}

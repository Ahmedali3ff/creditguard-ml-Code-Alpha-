"""
tests/test_prediction.py
Unit tests for the prediction pipeline.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.predict import DEFAULT_SAMPLE_APPLICANT, LABEL_MAP, format_prediction_output, predict_batch, predict_single
from src.feature_engineering import engineer_features, get_engineered_feature_lists
from src.preprocessing import build_preprocessor
from src.train import build_pipeline


@pytest.fixture
def fitted_pipeline():
    n = 40
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "checking_account_status": rng.choice(["< 0 DM", "no checking account", "0-200 DM"], n),
        "duration_months": rng.integers(6, 60, n).tolist(),
        "credit_history": rng.choice(["existing credits paid back duly till now", "critical account / other credits existing"], n),
        "purpose": rng.choice(["car (new)", "furniture/equipment"], n),
        "credit_amount": rng.integers(500, 15000, n).tolist(),
        "savings_account": rng.choice(["< 100 DM", ">= 1000 DM"], n),
        "employment_since": rng.choice(["1-4 years", ">= 7 years"], n),
        "installment_rate": rng.integers(1, 5, n).tolist(),
        "personal_status_sex": rng.choice(["male: single", "male: married/widowed"], n),
        "other_debtors": rng.choice(["none", "guarantor"], n),
        "present_residence_since": rng.integers(1, 5, n).tolist(),
        "property": rng.choice(["real estate", "car or other"], n),
        "age": rng.integers(20, 70, n).tolist(),
        "other_installment_plans": rng.choice(["none", "bank"], n),
        "housing": rng.choice(["own", "rent"], n),
        "num_existing_credits": rng.integers(1, 4, n).tolist(),
        "job": rng.choice(["skilled employee / official", "unskilled - resident"], n),
        "num_dependents": rng.integers(1, 3, n).tolist(),
        "telephone": rng.choice(["none", "yes, registered under customer name"], n),
        "foreign_worker": rng.choice(["yes", "no"], n),
    })
    y = pd.Series(rng.choice([0, 1], n), name="credit_risk")
    df_eng = engineer_features(df)
    pipeline = build_pipeline(LogisticRegression(max_iter=200, random_state=42))
    pipeline.fit(df_eng, y)
    return pipeline


class TestPredictSingle:
    def test_returns_valid_class(self, fitted_pipeline):
        cls, prob = predict_single(DEFAULT_SAMPLE_APPLICANT, pipeline=fitted_pipeline)
        assert cls in (0, 1)

    def test_probability_in_range(self, fitted_pipeline):
        _, prob = predict_single(DEFAULT_SAMPLE_APPLICANT, pipeline=fitted_pipeline)
        assert 0.0 <= prob <= 1.0

    def test_label_map_coverage(self):
        assert 0 in LABEL_MAP and 1 in LABEL_MAP


class TestPredictBatch:
    def test_batch_output_shape(self, fitted_pipeline):
        df = pd.DataFrame([DEFAULT_SAMPLE_APPLICANT] * 5)
        results = predict_batch(df, pipeline=fitted_pipeline)
        assert len(results) == 5

    def test_batch_columns_present(self, fitted_pipeline):
        df = pd.DataFrame([DEFAULT_SAMPLE_APPLICANT] * 3)
        results = predict_batch(df, pipeline=fitted_pipeline)
        assert "predicted_class" in results.columns
        assert "label" in results.columns
        assert "probability_good_risk" in results.columns

    def test_batch_classes_valid(self, fitted_pipeline):
        df = pd.DataFrame([DEFAULT_SAMPLE_APPLICANT] * 3)
        results = predict_batch(df, pipeline=fitted_pipeline)
        assert results["predicted_class"].isin([0, 1]).all()

    def test_batch_probabilities_in_range(self, fitted_pipeline):
        df = pd.DataFrame([DEFAULT_SAMPLE_APPLICANT] * 3)
        results = predict_batch(df, pipeline=fitted_pipeline)
        assert (results["probability_good_risk"].between(0.0, 1.0)).all()


class TestFormatOutput:
    def test_contains_disclaimer(self):
        output = format_prediction_output(1, 0.75)
        assert "DISCLAIMER" in output or "Educational" in output

    def test_contains_label_good(self):
        output = format_prediction_output(1, 0.85)
        assert "Good" in output

    def test_contains_label_bad(self):
        output = format_prediction_output(0, 0.25)
        assert "Bad" in output

    def test_handles_nan_probability(self):
        output = format_prediction_output(1, float("nan"))
        assert output is not None

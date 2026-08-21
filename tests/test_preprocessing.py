"""
tests/test_preprocessing.py
----------------------------
Unit tests for the preprocessing pipeline.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from src.feature_engineering import engineer_features, get_engineered_feature_lists
from src.preprocessing import build_preprocessor, get_feature_names


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Minimal synthetic dataset that mirrors the UCI German Credit schema."""
    return pd.DataFrame(
        {
            "checking_account_status": ["< 0 DM", "no checking account", "0-200 DM"],
            "duration_months": [12, 24, 36],
            "credit_history": [
                "existing credits paid back duly till now",
                "critical account / other credits existing",
                "all credits paid back duly",
            ],
            "purpose": ["car (new)", "furniture/equipment", "radio/television"],
            "credit_amount": [1500, 4000, 8000],
            "savings_account": ["< 100 DM", ">= 1000 DM", "unknown / no savings account"],
            "employment_since": ["1-4 years", ">= 7 years", "< 1 year"],
            "installment_rate": [2, 3, 4],
            "personal_status_sex": ["male: single", "female: divorced/separated/married", "male: married/widowed"],
            "other_debtors": ["none", "none", "guarantor"],
            "present_residence_since": [2, 4, 1],
            "property": ["real estate", "car or other", "unknown / no property"],
            "age": [28, 45, 33],
            "other_installment_plans": ["none", "bank", "none"],
            "housing": ["own", "rent", "for free"],
            "num_existing_credits": [1, 2, 1],
            "job": [
                "skilled employee / official",
                "management / self-employed / highly qualified",
                "unskilled - resident",
            ],
            "num_dependents": [1, 2, 1],
            "telephone": ["none", "yes, registered under customer name", "none"],
            "foreign_worker": ["yes", "no", "yes"],
        }
    )


# ---------------------------------------------------------------------------
# Feature engineering tests
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    def test_new_columns_added(self, sample_df):
        result = engineer_features(sample_df)
        for col in ["credit_per_month", "age_group", "high_credit_amount", "long_duration"]:
            assert col in result.columns, f"Missing engineered column: {col}"

    def test_original_df_unchanged(self, sample_df):
        original_cols = set(sample_df.columns)
        engineer_features(sample_df)
        assert set(sample_df.columns) == original_cols, "engineer_features must not mutate input"

    def test_credit_per_month_positive(self, sample_df):
        result = engineer_features(sample_df)
        assert (result["credit_per_month"] > 0).all()

    def test_long_duration_binary(self, sample_df):
        result = engineer_features(sample_df)
        assert set(result["long_duration"].unique()).issubset({0, 1})

    def test_high_credit_amount_binary(self, sample_df):
        result = engineer_features(sample_df)
        assert set(result["high_credit_amount"].unique()).issubset({0, 1})

    def test_age_group_is_string(self, sample_df):
        result = engineer_features(sample_df)
        assert pd.api.types.is_string_dtype(result["age_group"]) or result["age_group"].dtype == object


# ---------------------------------------------------------------------------
# Preprocessor tests
# ---------------------------------------------------------------------------

class TestPreprocessor:
    def test_builds_without_error(self):
        preprocessor = build_preprocessor()
        assert preprocessor is not None

    def test_fit_transform_shape(self, sample_df):
        df_eng = engineer_features(sample_df)
        num_feats, cat_feats = get_engineered_feature_lists()
        preprocessor = build_preprocessor(num_feats, cat_feats)
        X_transformed = preprocessor.fit_transform(df_eng)
        assert X_transformed.ndim == 2
        assert X_transformed.shape[0] == len(sample_df)

    def test_no_nan_after_transform(self, sample_df):
        df_eng = engineer_features(sample_df)
        num_feats, cat_feats = get_engineered_feature_lists()
        preprocessor = build_preprocessor(num_feats, cat_feats)
        X_transformed = preprocessor.fit_transform(df_eng)
        assert not np.isnan(X_transformed).any(), "Transformed array contains NaN values"

    def test_feature_names_length_matches_columns(self, sample_df):
        df_eng = engineer_features(sample_df)
        num_feats, cat_feats = get_engineered_feature_lists()
        preprocessor = build_preprocessor(num_feats, cat_feats)
        X_transformed = preprocessor.fit_transform(df_eng)
        feature_names = get_feature_names(preprocessor)
        assert len(feature_names) == X_transformed.shape[1]

    def test_transform_unknown_category_no_error(self, sample_df):
        """handle_unknown='ignore' must silently ignore unseen OHE categories."""
        df_eng = engineer_features(sample_df)
        num_feats, cat_feats = get_engineered_feature_lists()
        preprocessor = build_preprocessor(num_feats, cat_feats)
        preprocessor.fit(df_eng)

        # Introduce an unseen category
        test_df = df_eng.copy()
        test_df["purpose"] = "UNSEEN_CATEGORY"
        X_test = preprocessor.transform(test_df)
        assert X_test is not None

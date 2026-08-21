"""
feature_engineering.py
-----------------------
Domain-driven feature engineering for the UCI German Credit dataset.

All transformations are applied BEFORE the preprocessing pipeline so they
remain consistent between training and inference.  New features are derived
from existing ones — no external data is introduced.

DISCLAIMER: For educational use only.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES

logger = logging.getLogger(__name__)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add interpretable derived features to the dataset.

    New features
    ~~~~~~~~~~~~
    credit_per_month
        credit_amount / duration_months — average monthly financial burden.

    age_group
        Ordinal bucketing of age into life-stage bands.

    high_credit_amount
        Binary flag: credit_amount above the 75th-percentile threshold.

    long_duration
        Binary flag: duration_months > 24 (loan longer than 2 years).

    Parameters
    ----------
    df : pd.DataFrame
        Raw (or cleaned) DataFrame.  Must contain at least
        ``credit_amount``, ``duration_months``, and ``age``.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with additional feature columns appended.
    """
    df = df.copy()

    # ------------------------------------------------------------------
    # 1. Monthly credit burden
    # ------------------------------------------------------------------
    df["credit_per_month"] = (
        df["credit_amount"] / df["duration_months"].replace(0, 1)
    ).round(2)

    # ------------------------------------------------------------------
    # 2. Age group  (categorical — will be one-hot encoded)
    # ------------------------------------------------------------------
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 50, 75, 200],
        labels=["18-25", "26-35", "36-50", "51-75", "75+"],
        right=True,
    ).astype(str)

    # ------------------------------------------------------------------
    # 3. High credit amount flag
    # ------------------------------------------------------------------
    threshold = df["credit_amount"].quantile(0.75)
    df["high_credit_amount"] = (df["credit_amount"] > threshold).astype(int)

    # ------------------------------------------------------------------
    # 4. Long duration flag
    # ------------------------------------------------------------------
    df["long_duration"] = (df["duration_months"] > 24).astype(int)

    logger.info(
        "Feature engineering complete. New features: "
        "credit_per_month, age_group, high_credit_amount, long_duration"
    )

    return df


# ---------------------------------------------------------------------------
# Updated feature lists after engineering
# ---------------------------------------------------------------------------
ENGINEERED_NUMERICAL_FEATURES = NUMERICAL_FEATURES + [
    "credit_per_month",
    "high_credit_amount",
    "long_duration",
]

ENGINEERED_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES + [
    "age_group",
]


def get_engineered_feature_lists() -> tuple[list[str], list[str]]:
    """
    Return (numerical_features, categorical_features) after engineering.

    Returns
    -------
    tuple[list[str], list[str]]
    """
    return ENGINEERED_NUMERICAL_FEATURES, ENGINEERED_CATEGORICAL_FEATURES

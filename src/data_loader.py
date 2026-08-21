"""
data_loader.py
--------------
Loads and decodes the UCI Statlog (German Credit) dataset.

Dataset source
~~~~~~~~~~~~~~
    UCI Machine Learning Repository
    https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)

    Direct file URL (space-separated, no header):
    https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data

Column encoding reference
~~~~~~~~~~~~~~~~~~~~~~~~~
    The raw file has no header; columns are named A1–A20 plus the target.
    This module assigns human-readable names and decodes the categorical
    attribute meanings as documented in the UCI repository.

DISCLAIMER
~~~~~~~~~~
    This data loader is for EDUCATIONAL PURPOSES ONLY.
    The resulting dataset must not be used for real lending decisions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    RAW_DATA_PATH,
    RANDOM_STATE,
    STRATIFY_TARGET,
    TARGET_COLUMN,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Raw column names (UCI ordering, 1-indexed → 0-indexed here)
# ---------------------------------------------------------------------------
RAW_COLUMN_NAMES = [
    "checking_account_status",   # A1  – categorical
    "duration_months",           # A2  – numerical
    "credit_history",            # A3  – categorical
    "purpose",                   # A4  – categorical
    "credit_amount",             # A5  – numerical
    "savings_account",           # A6  – categorical
    "employment_since",          # A7  – categorical
    "installment_rate",          # A8  – numerical  (% of disposable income)
    "personal_status_sex",       # A9  – categorical
    "other_debtors",             # A10 – categorical
    "present_residence_since",   # A11 – numerical
    "property",                  # A12 – categorical
    "age",                       # A13 – numerical
    "other_installment_plans",   # A14 – categorical
    "housing",                   # A15 – categorical
    "num_existing_credits",      # A16 – numerical
    "job",                       # A17 – categorical
    "num_dependents",            # A18 – numerical
    "telephone",                 # A19 – categorical
    "foreign_worker",            # A20 – categorical
    TARGET_COLUMN,               # 1 = Good credit risk, 2 = Bad credit risk
]

# ---------------------------------------------------------------------------
# Categorical value maps  (original codes → readable labels)
# ---------------------------------------------------------------------------
CATEGORICAL_VALUE_MAPS: dict[str, dict] = {
    "checking_account_status": {
        "A11": "< 0 DM",
        "A12": "0–200 DM",
        "A13": ">= 200 DM",
        "A14": "no checking account",
    },
    "credit_history": {
        "A30": "no credits taken / all paid back duly",
        "A31": "all credits paid back duly",
        "A32": "existing credits paid back duly till now",
        "A33": "delay in paying off in the past",
        "A34": "critical account / other credits existing",
    },
    "purpose": {
        "A40": "car (new)",
        "A41": "car (used)",
        "A42": "furniture/equipment",
        "A43": "radio/television",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A47": "vacation",
        "A48": "retraining",
        "A49": "business",
        "A410": "others",
    },
    "savings_account": {
        "A61": "< 100 DM",
        "A62": "100–500 DM",
        "A63": "500–1000 DM",
        "A64": ">= 1000 DM",
        "A65": "unknown / no savings account",
    },
    "employment_since": {
        "A71": "unemployed",
        "A72": "< 1 year",
        "A73": "1–4 years",
        "A74": "4–7 years",
        "A75": ">= 7 years",
    },
    "personal_status_sex": {
        "A91": "male: divorced/separated",
        "A92": "female: divorced/separated/married",
        "A93": "male: single",
        "A94": "male: married/widowed",
        "A95": "female: single",
    },
    "other_debtors": {
        "A101": "none",
        "A102": "co-applicant",
        "A103": "guarantor",
    },
    "property": {
        "A121": "real estate",
        "A122": "building society savings / life insurance",
        "A123": "car or other",
        "A124": "unknown / no property",
    },
    "other_installment_plans": {
        "A141": "bank",
        "A142": "stores",
        "A143": "none",
    },
    "housing": {
        "A151": "rent",
        "A152": "own",
        "A153": "for free",
    },
    "job": {
        "A171": "unemployed / unskilled – non-resident",
        "A172": "unskilled – resident",
        "A173": "skilled employee / official",
        "A174": "management / self-employed / highly qualified",
    },
    "telephone": {
        "A191": "none",
        "A192": "yes, registered under customer name",
    },
    "foreign_worker": {
        "A201": "yes",
        "A202": "no",
    },
}


def load_raw_data(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the raw UCI German Credit dataset from disk.

    Parameters
    ----------
    path : Path, optional
        Override the default RAW_DATA_PATH from config.

    Returns
    -------
    pd.DataFrame
        Raw dataset with human-readable column names and decoded
        categorical values.  Target is recoded to 1 (good) / 0 (bad).

    Raises
    ------
    FileNotFoundError
        If the raw data file is not found.  Run scripts/download_data.py first.
    """
    data_path = path or RAW_DATA_PATH

    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at: {data_path}\n"
            "Please run:  python scripts/download_data.py\n"
            "Or manually download from:\n"
            "  https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "statlog/german/german.data\n"
            "and save it as:  data/raw/german_credit.csv"
        )

    logger.info("Loading raw dataset from %s", data_path)

    df = pd.read_csv(data_path, sep=" ", header=None, names=RAW_COLUMN_NAMES)

    logger.info("Raw dataset loaded: %d rows × %d columns", *df.shape)

    # Decode categorical codes to readable labels
    for col, mapping in CATEGORICAL_VALUE_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(df[col])

    # Recode target:  1 (Good) → 1,   2 (Bad) → 0
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({1: 1, 2: 0})

    logger.info(
        "Target distribution:\n%s",
        df[TARGET_COLUMN].value_counts().to_string(),
    )

    return df


def split_features_target(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features (X) from the target column (y).

    Parameters
    ----------
    df : pd.DataFrame
    target : str

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def train_test_split_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform a stratified train/test split.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset including target column.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split

    X, y = split_features_target(df)

    stratify = y if STRATIFY_TARGET else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    logger.info(
        "Split: train=%d, test=%d (test_size=%.0f%%)",
        len(X_train),
        len(X_test),
        TEST_SIZE * 100,
    )

    return X_train, X_test, y_train, y_test


def load_processed_splits() -> (
    Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
):
    """
    Load pre-saved processed train/test CSVs.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    return X_train, X_test, y_train, y_test


def save_processed_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Save train/test feature+target DataFrames to processed/ folder."""
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train.values

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values

    train_df.to_csv(PROCESSED_TRAIN_PATH, index=False)
    test_df.to_csv(PROCESSED_TEST_PATH, index=False)

    logger.info("Saved processed splits to %s", PROCESSED_TRAIN_PATH.parent)

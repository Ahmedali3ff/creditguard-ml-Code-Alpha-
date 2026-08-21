"""
preprocessing.py
----------------
Builds a scikit-learn ColumnTransformer preprocessing pipeline.

Design principles
~~~~~~~~~~~~~~~~~
- The pipeline is fitted ONLY on training data (no leakage).
- Numerical features: median imputation → StandardScaler.
- Categorical features: constant imputation → OneHotEncoder.
- A single ColumnTransformer object wraps both transformers.
- get_feature_names_out() is supported for explainability.

DISCLAIMER: For educational use only.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES

logger = logging.getLogger(__name__)


def build_preprocessor(
    numerical_features: List[str] = NUMERICAL_FEATURES,
    categorical_features: List[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """
    Build and return an unfitted ColumnTransformer preprocessing pipeline.

    Numerical pipeline
    ------------------
    1. SimpleImputer(strategy="median")  – robust to skewed distributions
    2. StandardScaler()                  – zero mean, unit variance

    Categorical pipeline
    --------------------
    1. SimpleImputer(strategy="constant", fill_value="missing")
    2. OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    Parameters
    ----------
    numerical_features : list of str
    categorical_features : list of str

    Returns
    -------
    ColumnTransformer (unfitted)
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ],
        memory=None,
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="missing"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ],
        memory=None,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    logger.debug(
        "Preprocessor built: %d numerical, %d categorical features",
        len(numerical_features),
        len(categorical_features),
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Extract the full list of output feature names from a fitted
    ColumnTransformer (works after calling .fit or .fit_transform).

    Parameters
    ----------
    preprocessor : ColumnTransformer (fitted)

    Returns
    -------
    list of str
    """
    return list(preprocessor.get_feature_names_out())


def fit_transform_preprocessor(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit the preprocessor on X_train, then transform both splits.

    Parameters
    ----------
    preprocessor : ColumnTransformer (unfitted)
    X_train : pd.DataFrame
    X_test : pd.DataFrame

    Returns
    -------
    X_train_transformed, X_test_transformed : np.ndarray, np.ndarray
    """
    logger.info("Fitting preprocessor on training data …")
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    logger.info(
        "Preprocessor fitted. Output shape: train=%s, test=%s",
        X_train_transformed.shape,
        X_test_transformed.shape,
    )

    return X_train_transformed, X_test_transformed

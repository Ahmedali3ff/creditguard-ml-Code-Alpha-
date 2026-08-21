"""
train.py
--------
Model training, cross-validation, and comparison for CreditGuard ML.

Trains four classifiers inside full sklearn Pipelines (preprocessor + model):
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. Gradient Boosting

Selects the best model based on ROC-AUC (cross-validated), with F1 as
a tiebreaker.  Saves the winning pipeline to disk with joblib.

DISCLAIMER: For educational use only.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import joblib

from src.config import (
    CV_FOLDS,
    DECISION_TREE_PARAMS,
    FIGURES_DIR,
    GRADIENT_BOOSTING_PARAMS,
    LOGISTIC_REGRESSION_PARAMS,
    MODEL_PIPELINE_PATH,
    MODEL_RESULTS_PATH,
    RANDOM_FOREST_PARAMS,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.feature_engineering import engineer_features, get_engineered_feature_lists
from src.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
def get_model_registry() -> Dict[str, object]:
    """Return a dict of {model_name: unfitted_estimator}."""
    return {
        "Logistic Regression": LogisticRegression(**LOGISTIC_REGRESSION_PARAMS),
        "Decision Tree": DecisionTreeClassifier(**DECISION_TREE_PARAMS),
        "Random Forest": RandomForestClassifier(**RANDOM_FOREST_PARAMS),
        "Gradient Boosting": GradientBoostingClassifier(**GRADIENT_BOOSTING_PARAMS),
    }


# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------
def build_pipeline(estimator) -> Pipeline:
    """
    Wrap a preprocessor + estimator in a single sklearn Pipeline.

    The preprocessor uses the engineered feature lists so the pipeline
    is consistent between training and inference.
    """
    num_features, cat_features = get_engineered_feature_lists()
    preprocessor = build_preprocessor(num_features, cat_features)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def cross_validate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = CV_FOLDS,
) -> Dict[str, float]:
    """
    Run stratified k-fold cross-validation and return mean ± std for key metrics.

    Parameters
    ----------
    pipeline : sklearn Pipeline (unfitted)
    X : pd.DataFrame  – feature matrix (training data only)
    y : pd.Series     – target (training data only)
    cv_folds : int

    Returns
    -------
    dict with keys: cv_accuracy, cv_precision, cv_recall, cv_f1, cv_roc_auc
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
    )

    return {
        "cv_accuracy_mean": float(np.mean(results["test_accuracy"])),
        "cv_accuracy_std": float(np.std(results["test_accuracy"])),
        "cv_precision_mean": float(np.mean(results["test_precision"])),
        "cv_recall_mean": float(np.mean(results["test_recall"])),
        "cv_f1_mean": float(np.mean(results["test_f1"])),
        "cv_f1_std": float(np.std(results["test_f1"])),
        "cv_roc_auc_mean": float(np.mean(results["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(results["test_roc_auc"])),
    }


# ---------------------------------------------------------------------------
# Hold-out evaluation
# ---------------------------------------------------------------------------
def evaluate_on_holdout(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """Compute test-set metrics for a fitted pipeline."""
    y_pred = pipeline.predict(X_test)
    y_proba = (
        pipeline.predict_proba(X_test)[:, 1]
        if hasattr(pipeline.named_steps["classifier"], "predict_proba")
        else None
    )

    metrics: Dict[str, float] = {
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }

    if y_proba is not None:
        metrics["test_roc_auc"] = float(roc_auc_score(y_test, y_proba))
    else:
        metrics["test_roc_auc"] = float("nan")

    return metrics


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[Dict, str, Pipeline]:
    """
    Train, cross-validate, and compare all models.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
    y_train, y_test : pd.Series

    Returns
    -------
    all_results : dict   – metrics for every model
    best_name   : str    – name of the selected model
    best_pipeline : Pipeline – fitted pipeline of the selected model
    """
    # Apply feature engineering
    X_train_eng = engineer_features(X_train)
    X_test_eng = engineer_features(X_test)

    model_registry = get_model_registry()
    all_results: Dict[str, Dict] = {}

    for model_name, estimator in model_registry.items():
        logger.info("=" * 60)
        logger.info("Training: %s", model_name)

        pipeline = build_pipeline(estimator)

        # Cross-validation on training set
        logger.info("  Running %d-fold cross-validation …", CV_FOLDS)
        t0 = time.time()
        cv_metrics = cross_validate_model(pipeline, X_train_eng, y_train)
        cv_time = time.time() - t0

        logger.info(
            "  CV ROC-AUC: %.4f ± %.4f  |  CV F1: %.4f ± %.4f  (%.1fs)",
            cv_metrics["cv_roc_auc_mean"],
            cv_metrics["cv_roc_auc_std"],
            cv_metrics["cv_f1_mean"],
            cv_metrics["cv_f1_std"],
            cv_time,
        )

        # Refit on full training set
        logger.info("  Fitting on full training set …")
        pipeline.fit(X_train_eng, y_train)

        # Hold-out test metrics
        test_metrics = evaluate_on_holdout(pipeline, X_test_eng, y_test)

        logger.info(
            "  Test  ROC-AUC: %.4f  |  F1: %.4f  |  Precision: %.4f  |  Recall: %.4f",
            test_metrics["test_roc_auc"],
            test_metrics["test_f1"],
            test_metrics["test_precision"],
            test_metrics["test_recall"],
        )

        all_results[model_name] = {
            **cv_metrics,
            **test_metrics,
            "fitted_pipeline": pipeline,
        }

    # ------------------------------------------------------------------
    # Model selection: highest CV ROC-AUC; F1 as tiebreaker
    # ------------------------------------------------------------------
    best_name = max(
        all_results,
        key=lambda k: (
            all_results[k]["cv_roc_auc_mean"],
            all_results[k]["cv_f1_mean"],
        ),
    )

    logger.info("=" * 60)
    logger.info("Selected model: %s (CV ROC-AUC=%.4f)", best_name,
                all_results[best_name]["cv_roc_auc_mean"])

    best_pipeline: Pipeline = all_results[best_name]["fitted_pipeline"]

    return all_results, best_name, best_pipeline


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------
def save_pipeline(pipeline: Pipeline, path: Path = MODEL_PIPELINE_PATH) -> None:
    """Persist the complete pipeline (preprocessor + model) to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Pipeline saved to %s", path)


def load_pipeline(path: Path = MODEL_PIPELINE_PATH) -> Pipeline:
    """Load a persisted pipeline from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"No saved pipeline found at {path}. "
            "Run  python scripts/train_model.py  first."
        )
    pipeline = joblib.load(path)
    logger.info("Pipeline loaded from %s", path)
    return pipeline


# ---------------------------------------------------------------------------
# Results serialisation
# ---------------------------------------------------------------------------
def save_results(
    all_results: Dict,
    best_name: str,
    path: Path = MODEL_RESULTS_PATH,
) -> None:
    """
    Save model comparison metrics to a JSON file.

    Strips non-serialisable objects (fitted_pipeline) before saving.
    """
    serialisable: Dict = {}
    for model_name, metrics in all_results.items():
        serialisable[model_name] = {
            k: v for k, v in metrics.items() if k != "fitted_pipeline"
        }

    output = {
        "best_model": best_name,
        "selection_criterion": "Highest cross-validated ROC-AUC (F1 tiebreaker)",
        "models": serialisable,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Results saved to %s", path)


def print_comparison_table(all_results: Dict) -> None:
    """Print a formatted model comparison table to stdout."""
    header = (
        f"{'Model':<25} {'CV ROC-AUC':>12} {'CV F1':>8} "
        f"{'Test ROC-AUC':>13} {'Test F1':>9} "
        f"{'Precision':>10} {'Recall':>8} {'Accuracy':>10}"
    )
    separator = "-" * len(header)

    print("\n" + separator)
    print(header)
    print(separator)

    for name, m in all_results.items():
        print(
            f"{name:<25} "
            f"{m['cv_roc_auc_mean']:>10.4f}   "
            f"{m['cv_f1_mean']:>6.4f}   "
            f"{m['test_roc_auc']:>11.4f}   "
            f"{m['test_f1']:>7.4f}   "
            f"{m['test_precision']:>8.4f}   "
            f"{m['test_recall']:>6.4f}   "
            f"{m['test_accuracy']:>8.4f}"
        )

    print(separator + "\n")

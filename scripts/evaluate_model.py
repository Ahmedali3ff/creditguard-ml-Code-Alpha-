"""
scripts/evaluate_model.py
-------------------------
Loads the saved pipeline and runs a full evaluation on the test set:
  - Classification report
  - Confusion matrix  (saved to reports/figures/)
  - ROC curve         (saved to reports/figures/)
  - Feature importance chart (saved to reports/figures/)
  - Error analysis

Usage
-----
    python scripts/evaluate_model.py

DISCLAIMER: For educational use only.
"""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    import json

    import numpy as np

    from src.config import MODEL_RESULTS_PATH, NUMERICAL_FEATURES
    from src.data_loader import load_processed_splits
    from src.evaluate import (
        error_analysis,
        plot_confusion_matrix,
        plot_roc_curve,
        print_and_save_classification_report,
    )
    from src.explainability import plot_feature_importance, print_feature_importance_table
    from src.feature_engineering import engineer_features
    from src.train import load_pipeline

    logger.info("=" * 65)
    logger.info("  CreditGuard ML  -  Evaluation Pipeline")
    logger.info("  EDUCATIONAL PROJECT - NOT for real credit decisions")
    logger.info("=" * 65)

    # Load artefacts
    logger.info("Loading saved pipeline ...")
    pipeline = load_pipeline()

    logger.info("Loading processed test split ...")
    X_train, X_test, y_train, y_test = load_processed_splits()

    # Apply feature engineering
    X_test_eng = engineer_features(X_test)

    # Predictions
    y_pred = pipeline.predict(X_test_eng)
    y_proba = (
        pipeline.predict_proba(X_test_eng)[:, 1]
        if hasattr(pipeline, "predict_proba")
        else None
    )

    # Classification report
    logger.info("Classification report:")
    print_and_save_classification_report(y_test, y_pred, model_name="Best Model")

    # Confusion matrix
    logger.info("Plotting confusion matrix ...")
    plot_confusion_matrix(y_test, y_pred)

    # ROC curve
    if y_proba is not None:
        logger.info("Plotting ROC curve ...")
        plot_roc_curve(y_test, y_proba)

    # Feature importance
    logger.info("Plotting feature importances ...")
    model_name = "Unknown"
    if MODEL_RESULTS_PATH.exists():
        with open(MODEL_RESULTS_PATH) as f:
            model_name = json.load(f).get("best_model", "Unknown")
    plot_feature_importance(pipeline, model_name=model_name)
    print_feature_importance_table(pipeline)

    # Error analysis
    logger.info("Running error analysis ...")
    error_analysis(X_test_eng, y_test, y_pred, numerical_cols=NUMERICAL_FEATURES)

    logger.info("Evaluation complete.  Figures saved to: reports/figures/")


if __name__ == "__main__":
    main()
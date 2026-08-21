"""
explainability.py
-----------------
Feature importance and model explainability for CreditGuard ML.

Supports:
  - Tree-based models: feature_importances_
  - Logistic Regression: absolute coefficients
  - Correct recovery of one-hot-encoded feature names from the pipeline

DISCLAIMER: Feature importance reflects association with model predictions,
NOT causation. For educational use only.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import FIGURE_DPI, FIGURE_FORMAT, FIGURES_DIR, SEABORN_STYLE

logger = logging.getLogger(__name__)
sns.set_style(SEABORN_STYLE)


def _save_fig(fig, filename, dpi=FIGURE_DPI):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"{filename}.{FIGURE_FORMAT}"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure saved: %s", out)


def _get_feature_names_from_pipeline(pipeline):
    return list(pipeline.named_steps["preprocessor"].get_feature_names_out())


def _get_importances(pipeline):
    feature_names = _get_feature_names_from_pipeline(pipeline)
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        return clf.feature_importances_, feature_names
    elif hasattr(clf, "coef_"):
        return np.abs(clf.coef_[0]), feature_names
    else:
        raise ValueError(f"Classifier {type(clf).__name__} does not expose importances.")


def get_top_features(pipeline, top_n=20):
    """Return a DataFrame of the top-N most important features."""
    importances, feature_names = _get_importances(pipeline)
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def plot_feature_importance(pipeline, model_name="Model", top_n=20, filename="feature_importance"):
    """Plot and save a horizontal bar chart of top-N feature importances."""
    top_df = get_top_features(pipeline, top_n=top_n)
    top_df["feature_label"] = (
        top_df["feature"]
        .str.replace("cat__", "", regex=False)
        .str.replace("num__", "", regex=False)
        .str.replace("_", " ")
    )
    fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.38)))
    palette = sns.color_palette("Blues_r", n_colors=len(top_df))
    ax.barh(top_df["feature_label"][::-1], top_df["importance"][::-1],
            color=palette, edgecolor="none")
    clf = pipeline.named_steps["classifier"]
    label = "Absolute Coefficient" if isinstance(clf, LogisticRegression) else "Importance Score"
    ax.set_xlabel(label, fontsize=11)
    ax.set_title(
        f"Top {top_n} Feature Importances - {model_name}\n(Association with predictions, not causation)",
        fontsize=12,
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, filename)
    logger.info("Top 5:\n%s", top_df.head(5).to_string(index=False))


def print_feature_importance_table(pipeline, top_n=20):
    """Print a text table of the top-N feature importances."""
    top_df = get_top_features(pipeline, top_n=top_n)
    print(f"\nTop {top_n} Feature Importances")
    print("=" * 50)
    print(f"{'Rank':<6} {'Feature':<45} {'Importance':>10}")
    print("-" * 50)
    for rank, row in enumerate(top_df.itertuples(), start=1):
        name = row.feature.replace("cat__", "").replace("num__", "")
        print(f"{rank:<6} {name:<45} {row.importance:>10.4f}")
    print()
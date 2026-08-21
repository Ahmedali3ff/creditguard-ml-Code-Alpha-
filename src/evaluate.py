"""
evaluate.py
-----------
Evaluation utilities: confusion matrix, ROC curve, classification report,
and all figure generation for the CreditGuard ML project.

All figures are saved under reports/figures/.

DISCLAIMER: For educational use only.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import (
    FIGURE_DPI,
    FIGURE_FORMAT,
    FIGURES_DIR,
    SEABORN_PALETTE,
    SEABORN_STYLE,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)
sns.set_style(SEABORN_STYLE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _save_fig(fig: plt.Figure, filename: str, dpi: int = FIGURE_DPI) -> Path:
    """Save a matplotlib figure and close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / f"{filename}.{FIGURE_FORMAT}"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure saved: %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model",
    filename: str = "confusion_matrix",
) -> Path:
    """
    Plot and save a styled confusion matrix.

    Parameters
    ----------
    y_true : array-like  – ground-truth labels
    y_pred : array-like  – predicted labels
    model_name : str
    filename : str       – output filename (without extension)

    Returns
    -------
    Path to saved figure
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Bad Risk (0)", "Good Risk (1)"],
    )
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")

    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)

    fig.tight_layout()
    return _save_fig(fig, filename)


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------
def plot_roc_curve(
    y_true: pd.Series,
    y_proba: np.ndarray,
    model_name: str = "Model",
    filename: str = "roc_curve",
) -> Path:
    """
    Plot and save the ROC curve with AUC annotation.

    Parameters
    ----------
    y_true  : array-like  – ground-truth labels
    y_proba : array-like  – predicted probabilities for the positive class
    model_name : str
    filename : str

    Returns
    -------
    Path to saved figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, color="#2196F3", label=f"{model_name}  (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("ROC Curve", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return _save_fig(fig, filename)


# ---------------------------------------------------------------------------
# Multi-model ROC comparison
# ---------------------------------------------------------------------------
def plot_roc_comparison(
    models_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    filename: str = "roc_comparison",
) -> Path:
    """
    Plot ROC curves for multiple models on the same axes.

    Parameters
    ----------
    models_data : {model_name: (y_true, y_proba)}
    filename : str

    Returns
    -------
    Path to saved figure
    """
    palette = sns.color_palette(SEABORN_PALETTE, n_colors=len(models_data))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")

    for (name, (y_true, y_proba)), color in zip(models_data.items(), palette):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name}  (AUC={auc:.4f})")

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("ROC Curve Comparison — All Models", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return _save_fig(fig, filename)


# ---------------------------------------------------------------------------
# Classification report
# ---------------------------------------------------------------------------
def print_and_save_classification_report(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model",
    filename: str = "classification_report",
) -> Dict:
    """
    Print the sklearn classification report and save it as JSON.

    Returns
    -------
    dict with per-class and macro/weighted averages
    """
    report_str = classification_report(
        y_true,
        y_pred,
        target_names=["Bad Risk (0)", "Good Risk (1)"],
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=["Bad Risk (0)", "Good Risk (1)"],
        zero_division=0,
        output_dict=True,
    )

    print(f"\nClassification Report — {model_name}")
    print("=" * 60)
    print(report_str)

    out_path = FIGURES_DIR.parent / f"{filename}.json"
    with open(out_path, "w") as f:
        json.dump(report_dict, f, indent=2)
    logger.info("Classification report saved: %s", out_path)

    return report_dict


# ---------------------------------------------------------------------------
# EDA figures
# ---------------------------------------------------------------------------
def plot_target_distribution(
    y: pd.Series,
    filename: str = "target_distribution",
) -> Path:
    """Bar chart of target class counts and percentages."""
    counts = y.value_counts().sort_index()
    labels = ["Bad Risk (0)", "Good Risk (1)"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=["#EF5350", "#42A5F5"], edgecolor="white")

    for bar, count in zip(bars, counts.values):
        pct = count / counts.sum() * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Target Class Distribution", fontsize=13)
    ax.set_xlabel("Credit Risk Class", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return _save_fig(fig, filename)


def plot_missing_values(
    df: pd.DataFrame,
    filename: str = "missing_values",
) -> Path:
    """Horizontal bar chart of missing value counts per column."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)

    if missing.empty:
        logger.info("No missing values found — skipping missing_values figure.")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=14)
        ax.axis("off")
        ax.set_title("Missing Values", fontsize=13)
        fig.tight_layout()
        return _save_fig(fig, filename)

    fig, ax = plt.subplots(figsize=(8, max(4, len(missing) * 0.4)))
    missing.plot(kind="barh", ax=ax, color="#FF7043")
    ax.set_title("Missing Values per Column", fontsize=13)
    ax.set_xlabel("Missing Count", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save_fig(fig, filename)


def plot_numerical_distributions(
    df: pd.DataFrame,
    numerical_cols: List[str],
    target_col: str = TARGET_COLUMN,
    filename: str = "numerical_distributions",
) -> Path:
    """Grid of histograms for numerical features, coloured by target."""
    cols = [c for c in numerical_cols if c in df.columns]
    n = len(cols)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3))
    axes = axes.flatten() if n > 1 else [axes]
    palette = {0: "#EF5350", 1: "#42A5F5"}

    for ax, col in zip(axes, cols):
        for label, grp in df.groupby(target_col):
            ax.hist(
                grp[col].dropna(),
                bins=25,
                alpha=0.6,
                color=palette[label],
                label=f"{'Good' if label == 1 else 'Bad'} Risk",
                edgecolor="none",
            )
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.3)

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#42A5F5", alpha=0.6),
        plt.Rectangle((0, 0), 1, 1, color="#EF5350", alpha=0.6),
    ]
    fig.legend(handles, ["Good Risk", "Bad Risk"], loc="upper right", fontsize=9)
    fig.suptitle("Numerical Feature Distributions by Credit Risk", fontsize=13, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, filename)


def plot_categorical_distributions(
    df: pd.DataFrame,
    categorical_cols: List[str],
    target_col: str = TARGET_COLUMN,
    filename: str = "categorical_distributions",
) -> Path:
    """Stacked bar charts for categorical feature distributions."""
    cols = [c for c in categorical_cols if c in df.columns]
    n = len(cols)
    ncols = 2
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 3.5))
    axes = axes.flatten() if n > 1 else [axes]

    for ax, col in zip(axes, cols):
        ct = (
            df.groupby([col, target_col])
            .size()
            .unstack(fill_value=0)
            .rename(columns={0: "Bad Risk", 1: "Good Risk"})
        )
        ct.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=["#EF5350", "#42A5F5"],
            edgecolor="none",
        )
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.tick_params(axis="y", labelsize=8)
        ax.get_legend().remove()
        ax.grid(axis="y", alpha=0.3)

    for ax in axes[n:]:
        ax.set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#42A5F5"),
        plt.Rectangle((0, 0), 1, 1, color="#EF5350"),
    ]
    fig.legend(handles, ["Good Risk", "Bad Risk"], loc="upper right", fontsize=9)
    fig.suptitle("Categorical Feature Distributions by Credit Risk", fontsize=13, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, filename)


def plot_correlation_matrix(
    df: pd.DataFrame,
    numerical_cols: List[str],
    filename: str = "correlation_matrix",
) -> Path:
    """Heatmap of the Pearson correlation matrix for numerical features."""
    cols = [c for c in numerical_cols if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Numerical Feature Correlation Matrix", fontsize=13)
    fig.tight_layout()
    return _save_fig(fig, filename)


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------
def error_analysis(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    numerical_cols: List[str],
) -> pd.DataFrame:
    """
    Compare feature distributions between correct and misclassified samples.

    Returns
    -------
    pd.DataFrame  – summary table of mean feature values by error type
    """
    analysis_df = X_test.copy()
    analysis_df["true_label"] = y_test.values
    analysis_df["predicted"] = y_pred
    analysis_df["correct"] = (analysis_df["true_label"] == analysis_df["predicted"]).astype(int)

    analysis_df["error_type"] = "Correct"
    fp_mask = (analysis_df["true_label"] == 0) & (analysis_df["predicted"] == 1)
    fn_mask = (analysis_df["true_label"] == 1) & (analysis_df["predicted"] == 0)
    analysis_df.loc[fp_mask, "error_type"] = "False Positive"
    analysis_df.loc[fn_mask, "error_type"] = "False Negative"

    num_cols_present = [c for c in numerical_cols if c in analysis_df.columns]
    summary = analysis_df.groupby("error_type")[num_cols_present].mean().round(2)

    logger.info(
        "Error analysis: %d FP, %d FN, %d correct",
        fp_mask.sum(),
        fn_mask.sum(),
        analysis_df["correct"].sum(),
    )

    print("\nError Analysis — Mean Feature Values by Error Type")
    print("=" * 60)
    print(summary.to_string())
    print()

    return analysis_df

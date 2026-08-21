"""
config.py
---------
Central configuration for the CreditGuard ML project.

All paths, random seeds, model hyperparameters, and feature definitions
are stored here to keep the rest of the codebase free of hard-coded values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Ensure output directories exist at import time
for _dir in (PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
RAW_DATA_FILENAME = "german_credit.csv"
RAW_DATA_PATH = RAW_DATA_DIR / RAW_DATA_FILENAME

PROCESSED_TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
PROCESSED_TEST_PATH = PROCESSED_DATA_DIR / "test.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.20
STRATIFY_TARGET: bool = True

# ---------------------------------------------------------------------------
# Target column
# ---------------------------------------------------------------------------
TARGET_COLUMN: str = "credit_risk"

# Mapping: original UCI encoding  1 = Good, 2 = Bad  →  1 = Good, 0 = Bad
TARGET_POSITIVE_LABEL: int = 1   # "good credit risk"
TARGET_NEGATIVE_LABEL: int = 0   # "bad credit risk"

# ---------------------------------------------------------------------------
# Feature groups  (UCI Statlog German Credit dataset)
# ---------------------------------------------------------------------------
# After renaming the raw columns to human-readable names (see data_loader.py)

NUMERICAL_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "present_residence_since",
    "age",
    "num_existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES = [
    "checking_account_status",
    "credit_history",
    "purpose",
    "savings_account",
    "employment_since",
    "personal_status_sex",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Model pipeline output
# ---------------------------------------------------------------------------
MODEL_PIPELINE_PATH = MODELS_DIR / "credit_scoring_pipeline.joblib"
MODEL_RESULTS_PATH = REPORTS_DIR / "model_results.json"

# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
CV_FOLDS: int = 5

# ---------------------------------------------------------------------------
# Hyperparameters (kept intentionally simple for an internship project)
# ---------------------------------------------------------------------------
LOGISTIC_REGRESSION_PARAMS: dict = {
    "C": 1.0,
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "solver": "lbfgs",
}

DECISION_TREE_PARAMS: dict = {
    "max_depth": 6,
    "min_samples_split": 20,
    "min_samples_leaf": 10,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

RANDOM_FOREST_PARAMS: dict = {
    "n_estimators": 200,
    "max_depth": 8,
    "min_samples_split": 20,
    "min_samples_leaf": 10,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

GRADIENT_BOOSTING_PARAMS: dict = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "random_state": RANDOM_STATE,
}

# ---------------------------------------------------------------------------
# Figure styling
# ---------------------------------------------------------------------------
FIGURE_DPI: int = 150
FIGURE_FORMAT: str = "png"
SEABORN_STYLE: str = "whitegrid"
SEABORN_PALETTE: str = "Set2"

<p align="center">
  <img src="docs/banner.svg" alt="CreditGuard ML" width="100%"/>
</p>

# CreditGuard ML

### Educational Credit Risk Classification with Explainable Machine Learning

> **DISCLAIMER — EDUCATIONAL PROJECT ONLY**
> This project was built as an internship portfolio piece to demonstrate a complete ML workflow.
> The model must **not** be used to make real credit or lending decisions.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Exploratory Data Analysis](#3-exploratory-data-analysis)
4. [Preprocessing Pipeline](#4-preprocessing-pipeline)
5. [Feature Engineering](#5-feature-engineering)
6. [Models](#6-models)
7. [Evaluation](#7-evaluation)
8. [Explainability](#8-explainability)
9. [Results](#9-results)
10. [How to Run](#10-how-to-run)
11. [Project Structure](#11-project-structure)
12. [Responsible AI](#12-responsible-ai)
13. [Limitations & Future Work](#13-limitations--future-work)
14. [Technologies](#14-technologies)
15. [License](#15-license)

---

## 1. Problem Statement

Financial institutions face the challenge of distinguishing creditworthy applicants from those
likely to default. Misclassifying a bad-risk applicant as good risk leads to financial loss,
while rejecting a good-risk applicant means lost revenue and potential unfairness.

**Goal:** Build an interpretable binary classifier that predicts whether a loan applicant
represents **Good Credit Risk (1)** or **Bad Credit Risk (0)**, using structured applicant
data — and explain *why* the model reaches each decision.

This project demonstrates the full ML lifecycle:

- Rigorous EDA and data quality checks
- Reproducible preprocessing and feature engineering pipelines
- Multi-model training with cross-validated comparison
- Evaluation beyond accuracy (ROC-AUC, F1, precision/recall)
- Feature-importance explainability for model transparency

---

## 2. Dataset

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository — Statlog (German Credit) |
| Instances | 1,000 |
| Features | 20 (7 numerical, 13 categorical) |
| Target | 1 = Good Risk, 0 = Bad Risk |
| Class distribution | 70 % Good / 30 % Bad |
| URL | https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data) |

```bash
python scripts/download_data.py
```

Key features include checking-account status, loan duration, credit history, loan purpose,
credit amount, savings, employment length, personal status, age, and housing type.

---

## 3. Exploratory Data Analysis

The EDA notebook (`notebooks/01_data_exploration.ipynb`) covers:

- **Class imbalance** — 70 / 30 split; addressed via class-weighted models rather than
  over/under-sampling, to preserve original distribution.
- **Numerical distributions** — `credit_amount` and `duration_months` are right-skewed;
  `age` is roughly normal.
- **Categorical cardinality** — `purpose` has 11 categories; one-hot encoding is applied
  after grouping rare values.
- **Correlations** — `credit_amount` and `duration_months` are moderately correlated
  (r ≈ 0.62), motivating the engineered `credit_per_month` ratio.
- **Target vs. features** — applicants with *no checking account* are disproportionately
  classified as good risk; applicants with negative balances show higher default rates.

---

## 4. Preprocessing Pipeline

Implemented in `src/preprocessing.py` and orchestrated by `scripts/train_model.py`.

| Step | Detail |
|---|---|
| Train / test split | 80 % / 20 %, stratified on target, `random_state=42` |
| Numerical scaling | `StandardScaler` — zero mean, unit variance |
| Categorical encoding | `OneHotEncoder` (drop first, handle unknown = ignore) |
| Missing values | None present; robustness guard included |
| Pipeline | `sklearn.pipeline.Pipeline` wrapping column transformer + estimator |

The entire pipeline is serialised to `models/credit_scoring_pipeline.joblib` so that
inference always applies identical transformations to new data.

```python
from src.preprocessing import build_preprocessor
preprocessor = build_preprocessor(numerical_cols, categorical_cols)
```

---

## 5. Feature Engineering

Implemented in `src/feature_engineering.py` and applied before the sklearn pipeline.

| Feature | Type | Description |
|---|---|---|
| `credit_per_month` | Numerical | `credit_amount / duration_months` — monthly repayment burden |
| `age_group` | Categorical | Life-stage bucket: 18-25, 26-35, 36-50, 51-75, 75+ |
| `high_credit_amount` | Binary | 1 if `credit_amount` > 75th-percentile threshold |
| `long_duration` | Binary | 1 if `duration_months` > 24 |

`credit_per_month` becomes the **2nd most important feature** in the final Random Forest,
validating the intuition that repayment burden matters more than raw loan size alone.

---

## 6. Models

Four scikit-learn estimators were evaluated, each wrapped in the preprocessing pipeline
and trained with `class_weight='balanced'` to handle the 70/30 imbalance.

| Model | Key Hyperparameters |
|---|---|
| Logistic Regression | `C=1.0`, `max_iter=1000`, `solver='lbfgs'` |
| Decision Tree | `max_depth=10`, `min_samples_split=5` |
| Random Forest | `n_estimators=100`, `max_depth=10`, `min_samples_split=5` |
| Gradient Boosting | `n_estimators=100`, `learning_rate=0.1`, `max_depth=3` |

Cross-validation used **5-fold stratified CV** with `ROC-AUC` as the primary scoring metric.

---

## 7. Evaluation

Evaluation script: `scripts/evaluate_model.py` → generates figures in `reports/figures/`.

**Metrics philosophy:**

- **ROC-AUC** — primary selection metric; measures discrimination ability across all
  decision thresholds.
- **F1** — harmonic mean of precision and recall; balances both error types.
- **Precision** — of applicants flagged as good risk, how many actually are?
- **Recall** — of all true good-risk applicants, how many did we catch?
- **Accuracy** — included for completeness; misleading on imbalanced data.

**Error analysis:**

| Outcome | Count | Avg Duration (mo) | Avg Credit (DM) |
|---|---|---|---|
| Correct | 137 | 19.9 | 3,370 |
| False Negative (missed bad risk) | 47 | 24.6 | 4,079 |
| False Positive (flagged good as bad) | 16 | 22.3 | 4,326 |

Misclassified samples cluster around **larger loan amounts and longer durations** — the
boundary between risk classes is blurred in that region.

**Generated figures:**

| Figure | Path |
|---|---|
| Confusion matrix | `reports/figures/confusion_matrix.png` |
| ROC curve | `reports/figures/roc_curve.png` |
| Feature importance | `reports/figures/feature_importance.png` |

---

## 8. Explainability

Implemented in `src/explainability.py`.

Feature importances are derived from the Random Forest's internal Gini-impurity decrease,
averaged across all trees. They indicate which features the model *uses most* to split
decisions — **not** causal relationships.

**Top 5 Features (Random Forest):**

| Rank | Feature | Importance |
|---|---|---|
| 1 | `checking_account_status`: no checking account | 0.1456 |
| 2 | `credit_per_month` *(engineered)* | 0.0847 |
| 3 | `duration_months` | 0.0802 |
| 4 | `checking_account_status`: < 0 DM | 0.0800 |
| 5 | `credit_amount` | 0.0667 |

The dominance of `checking_account_status` aligns with domain knowledge: applicants
without a checking account or with negative balances are historically higher risk.
The appearance of `credit_per_month` in 2nd place validates the feature-engineering step.

---

## 9. Results

### Model Comparison

| Model | CV ROC-AUC | CV F1 | Test ROC-AUC | Test F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7874 | 0.7992 | 0.7565 | 0.7352 | 0.8230 | 0.6643 | 0.6650 |
| Decision Tree | 0.7169 | 0.7001 | 0.7007 | 0.7273 | 0.8142 | 0.6571 | 0.6550 |
| **Random Forest (SELECTED)** | **0.7906** | 0.7826 | **0.7919** | 0.7470 | **0.8532** | 0.6643 | **0.6850** |
| Gradient Boosting | 0.7885 | **0.8436** | 0.7724 | **0.8333** | 0.8108 | **0.8571** | 0.7600 |

**Selected model: Random Forest** — highest cross-validated ROC-AUC (0.7906) combined
with the best test-set precision (0.8532). In a credit-risk context, precision on the
*good-risk* class matters: falsely approving a bad-risk applicant carries a higher cost
than a missed approval.

### Classification Report (Random Forest, Test Set)

```
              precision    recall  f1-score   support

   Bad Risk       0.60      0.76      0.67        60
  Good Risk       0.85      0.73      0.79       140

    accuracy                           0.74       200
   macro avg       0.73      0.74      0.73       200
weighted avg       0.78      0.74      0.75       200
```

---

## 10. How to Run

### Prerequisites

```bash
git clone https://github.com/your-username/creditguard-ml.git
cd creditguard-ml
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### Step-by-Step

```bash
# 1. Download the UCI German Credit dataset
python scripts/download_data.py

# 2. Train all four models and save the best pipeline
python scripts/train_model.py

# 3. Evaluate the saved model — generates figures and reports
python scripts/evaluate_model.py

# 4. Run inference for a sample applicant
python scripts/predict.py

# 5. Run the full test suite
pytest
```

All artefacts (model, figures, reports) are written to their respective directories
automatically. No manual path configuration is required.

---

## 11. Project Structure

```
creditguard-ml/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
│
├── data/
│   ├── raw/
│   │   └── german_credit.csv          # downloaded by scripts/download_data.py
│   └── processed/
│       ├── train.csv                  # 80 % split
│       └── test.csv                   # 20 % split
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/
│   ├── config.py                      # paths, constants, column definitions
│   ├── data_loader.py                 # load raw / processed data
│   ├── feature_engineering.py         # engineered features
│   ├── preprocessing.py               # sklearn pipeline builder
│   ├── train.py                       # model training logic
│   ├── evaluate.py                    # metrics + plots
│   ├── explainability.py              # feature importance
│   └── predict.py                     # inference wrapper
│
├── scripts/
│   ├── download_data.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
│
├── models/
│   └── credit_scoring_pipeline.joblib # serialised best-model pipeline
│
├── reports/
│   ├── model_results.json
│   ├── classification_report.json
│   └── figures/
│       ├── confusion_matrix.png
│       ├── roc_curve.png
│       └── feature_importance.png
│
└── tests/
    ├── test_preprocessing.py
    └── test_prediction.py
```

---

## 12. Responsible AI

This project handles personal financial data and must be understood in its proper context.

| Concern | Detail |
|---|---|
| Historical bias | Data originates from 1970s West Germany. Social, economic, and demographic patterns differ substantially from any modern population. |
| Protected attribute | The dataset contains `personal_status_sex`. This attribute **must not** be used in any real lending system. It is retained here only for academic completeness. |
| No fairness audit | No demographic-parity, equalised-odds, or individual-fairness analysis has been performed. Subgroup performance may vary significantly. |
| Not calibrated | Predicted probabilities are not calibrated. They cannot be interpreted as true default probabilities. |
| No regulatory review | This model has not undergone any legal, compliance, or ethical review. It does not meet the requirements of GDPR, the EU AI Act, ECOA, or any other regulation. |
| **No real decisions** | **This model must never be used to make or inform actual credit or lending decisions.** |

---

## 13. Limitations & Future Work

### Current Limitations

1. **Small dataset** — 1,000 samples provide limited statistical power and may not capture
   rare but important patterns.
2. **Historical data** — 1970s West German demographics and economic conditions are not
   representative of any modern population or geography.
3. **No fairness audit** — Subgroup analysis across age, gender, or other protected
   characteristics has not been conducted.
4. **Manual hyperparameters** — No grid search or Bayesian optimisation; reported metrics
   reflect a single hyperparameter configuration.
5. **Uncalibrated probabilities** — Raw model outputs are not calibrated; they should not
   be treated as true posterior probabilities.

### Future Improvements

| Improvement | Benefit |
|---|---|
| SHAP values | Instance-level explanations — *why* this specific applicant was scored this way |
| Fairness metrics | Demographic parity and equalised odds across protected groups |
| Calibration curve | Align predicted probabilities with empirical frequencies |
| Grid search / Bayesian optimisation | Systematic hyperparameter tuning for better generalisation |
| Streamlit demo app | Interactive UI to explore predictions and feature contributions |
| GitHub Actions CI | Automated test runs on every push |

---

## 14. Technologies

| Category | Library / Tool |
|---|---|
| Language | Python 3.9+ |
| Data manipulation | pandas, numpy |
| Machine learning | scikit-learn |
| Visualisation | matplotlib, seaborn |
| Model serialisation | joblib |
| Statistical utilities | scipy |
| Testing | pytest |
| Notebooks | Jupyter |

---

## 15. License

MIT License — Educational and portfolio use only.

> Permission is granted, free of charge, to any person obtaining a copy of this software
> to use, copy, modify, merge, and distribute it for **non-commercial, educational purposes**,
> subject to the condition that the above disclaimer is included in all copies.
>
> **The software is provided "as is", without warranty of any kind.**
> The authors accept no liability for any use of this model in real financial decisions.

See [LICENSE](LICENSE) for the full text.

---

*Built as an internship portfolio project. Not intended for production use.*

"""
scripts/predict.py
------------------
Interactive inference script for CreditGuard ML.

Predicts credit risk for a sample applicant using the saved pipeline.

Usage
-----
    python scripts/predict.py               # uses built-in sample
    python scripts/predict.py --custom      # prompts for input values

DISCLAIMER: Educational model prediction - NOT a real credit decision.
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.WARNING)


def main() -> None:
    from src.predict import (
        DEFAULT_SAMPLE_APPLICANT,
        format_prediction_output,
        predict_single,
    )

    parser = argparse.ArgumentParser(
        description="CreditGuard ML - Educational Credit Risk Prediction"
    )
    parser.add_argument(
        "--custom", action="store_true",
        help="Enter custom applicant values interactively."
    )
    args = parser.parse_args()

    if args.custom:
        print("\nEnter applicant details (press Enter to use default value):\n")
        applicant = {}
        for key, default in DEFAULT_SAMPLE_APPLICANT.items():
            raw = input(f"  {key} [{default}]: ").strip()
            applicant[key] = raw if raw else default
            # Coerce numeric fields
            try:
                applicant[key] = int(applicant[key])
            except (ValueError, TypeError):
                pass
    else:
        print("\nUsing built-in sample applicant (run with --custom to enter your own).")
        applicant = DEFAULT_SAMPLE_APPLICANT

    print("\nApplicant features:")
    for k, v in applicant.items():
        print(f"  {k}: {v}")

    print("\nRunning prediction ...")
    predicted_class, probability = predict_single(applicant)
    print(format_prediction_output(predicted_class, probability, applicant))


if __name__ == "__main__":
    main()
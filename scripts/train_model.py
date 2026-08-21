"""
scripts/train_model.py
End-to-end training script for CreditGuard ML.
Usage: python scripts/train_model.py
DISCLAIMER: For educational use only.
"""
import logging, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
def main():
    from src.data_loader import load_raw_data, save_processed_splits, train_test_split_data
    from src.train import print_comparison_table, save_pipeline, save_results, train_all_models
    logger.info("=" * 65)
    logger.info("  CreditGuard ML  -  Training Pipeline")
    logger.info("  EDUCATIONAL PROJECT - NOT for real credit decisions")
    logger.info("=" * 65)
    logger.info("Step 1/5  Loading raw dataset ...")
    df = load_raw_data()
    logger.info("Dataset: %d rows x %d columns", *df.shape)
    logger.info("Step 2/5  Splitting train/test ...")
    X_train, X_test, y_train, y_test = train_test_split_data(df)
    save_processed_splits(X_train, X_test, y_train, y_test)
    logger.info("Step 3/5  Training & cross-validating all models ...")
    all_results, best_name, best_pipeline = train_all_models(X_train, X_test, y_train, y_test)
    logger.info("Step 4/5  Model comparison:")
    print_comparison_table(all_results)
    logger.info("Step 5/5  Saving artefacts ...")
    save_pipeline(best_pipeline)
    save_results(all_results, best_name)
    logger.info("Training complete.  Best model: %s", best_name)
    logger.info("Pipeline saved to:  models/credit_scoring_pipeline.joblib")
    logger.info("Results saved to:   reports/model_results.json")
if __name__ == "__main__":
    main()
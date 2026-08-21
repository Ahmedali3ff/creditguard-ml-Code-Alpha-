"""
scripts/download_data.py
Downloads the UCI Statlog (German Credit) dataset.
Usage: python scripts/download_data.py
"""
import logging, sys, urllib.request
from pathlib import Path
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import RAW_DATA_PATH
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
def download_dataset(url=UCI_URL, dest=RAW_DATA_PATH):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.info("Dataset already exists at %s - skipping.", dest); return
    logger.info("Downloading UCI German Credit dataset from:\n  %s", url)
    try:
        urllib.request.urlretrieve(url, dest)
        logger.info("Saved to: %s", dest)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        logger.error("Manual: save from %s to %s", url, dest)
        sys.exit(1)
    lines = dest.read_text().strip().splitlines()
    logger.info("Dataset: %d rows.", len(lines))
    if len(lines) < 900:
        logger.warning("Fewer than 900 rows - file may be incomplete.")
if __name__ == "__main__":
    download_dataset()
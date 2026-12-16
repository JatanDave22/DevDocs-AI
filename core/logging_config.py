
import logging
from pathlib import Path

# Project log directory
PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_DIR / "logs"

# Create logs directory if it doesn't exist
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "devdocs.log"


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,

        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",

        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_FILE, encoding="utf-8")
        ],

        force=True
    )

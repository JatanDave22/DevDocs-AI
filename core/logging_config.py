
import logging
from pathlib import Path

# Project log directory
PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_DIR / "logs"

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

    # Suppress unnecessary third-party logs
    noisy_loggers = [
        "httpx",
        "httpcore",
        "httpx2",
        "urllib3",
        "sentence_transformers",
        "transformers",
        "huggingface_hub",
        "langchain",
        "langchain_core",
        "langchain_community",
        "groq",
        "openai",
        "chromadb",
        "filelock",
    ]

    for logger_name in noisy_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


import logging
import time
from pathlib import Path

from config import PROJECT_DIR

logger = logging.getLogger(__name__)


def load_embedding_model():
    start = time.perf_counter()

    logger.info("Starting embedding model initialization")

    logger.info("Importing HuggingFaceEmbeddings")
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info(
        "Import completed in %.2f seconds",
        time.perf_counter() - start,
    )

    model_path = PROJECT_DIR / "models" / "embedding_model"

    logger.info("Loading model from: %s", model_path)

    model_start = time.perf_counter()

    embedding_model = HuggingFaceEmbeddings(
        model_name=str(model_path),
        model_kwargs={
            "device": "cpu",
            "local_files_only": True,
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )

    logger.info(
        "Model initialization completed in %.2f seconds",
        time.perf_counter() - model_start,
    )

    logger.info(
        "Total embedding initialization time: %.2f seconds",
        time.perf_counter() - start,
    )

    return embedding_model

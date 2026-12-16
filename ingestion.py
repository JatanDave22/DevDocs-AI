
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from core.exceptions import DocumentLoadError


logger = logging.getLogger(__name__)


def load_pdf(file_path):
    """Load a PDF and return LangChain Document objects."""

    file_path = Path(file_path)

    # Check whether the file exists
    if not file_path.exists():
        raise DocumentLoadError(f"PDF not found: {file_path}")

    # Check file format
    if file_path.suffix.lower() != ".pdf":
        raise DocumentLoadError("Only PDF files are supported.")

    try:
        logger.info("Loading PDF: %s", file_path.name)

        loader = PyPDFLoader(str(file_path))
        documents = loader.load()

        if not documents:
            raise DocumentLoadError(
                f"No content could be extracted from: {file_path.name}"
            )

        # Add a stable filename field to each page's metadata.
        for document in documents:
            document.metadata["source_file"] = file_path.name

        logger.info(
            "Successfully loaded PDF: %s | Pages: %d",
            file_path.name,
            len(documents),
        )

        return documents

    except DocumentLoadError:
        raise

    except Exception as exc:
        logger.exception("Failed to load PDF: %s", file_path.name)

        raise DocumentLoadError(
            f"Failed to load PDF '{file_path.name}': {exc}"
        ) from exc

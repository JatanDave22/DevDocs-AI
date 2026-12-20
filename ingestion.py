
import logging
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)

from core.exceptions import DocumentLoadError


logger = logging.getLogger(__name__)


SUPPORTED_FORMATS = {".pdf", ".txt", ".md"}


def load_document(file_path):
    """Load a supported document and return LangChain Document objects."""

    file_path = Path(file_path)

    # Check whether the file exists
    if not file_path.exists():
        raise DocumentLoadError(f"Document not found: {file_path}")

    if not file_path.is_file():
        raise DocumentLoadError(f"Not a file: {file_path}")

    # Identify file format
    file_extension = file_path.suffix.lower()

    if file_extension not in SUPPORTED_FORMATS:
        raise DocumentLoadError(
            f"Unsupported file format: {file_extension}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    try:
        logger.info(
            "Loading document: %s | Format: %s",
            file_path.name,
            file_extension,
        )

        # Select loader based on file format
        if file_extension == ".pdf":
            loader = PyPDFLoader(str(file_path))

        else:
            # Used for TXT and Markdown files
            loader = TextLoader(
                str(file_path),
                encoding="utf-8",
            )

        documents = loader.load()

        if not documents:
            raise DocumentLoadError(
                f"No content could be extracted from: {file_path.name}"
            )

        # Standardize metadata
        for document in documents:
            document.metadata["source_file"] = file_path.name
            document.metadata["source"] = file_path.name
            document.metadata["file_type"] = file_extension.lstrip(".")

        logger.info(
            "Successfully loaded document: %s | Document objects: %d",
            file_path.name,
            len(documents),
        )

        return documents

    except DocumentLoadError:
        raise

    except Exception as exc:
        logger.exception(
            "Failed to load document: %s",
            file_path.name,
        )

        raise DocumentLoadError(
            f"Failed to load '{file_path.name}': {exc}"
        ) from exc


def load_documents(file_paths):
    """Load multiple supported documents."""

    all_documents = []

    for file_path in file_paths:
        documents = load_document(file_path)
        all_documents.extend(documents)

    return all_documents


# def load_pdf(file_path):
#     """Backward-compatible PDF-only loader."""

#     file_path = Path(file_path)

#     if file_path.suffix.lower() != ".pdf":
#         raise DocumentLoadError("Only PDF files are supported.")

#     return load_document(file_path)

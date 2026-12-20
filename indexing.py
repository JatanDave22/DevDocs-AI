
import logging
import hashlib
from pathlib import Path

from ingestion import load_document
from chunking import split_documents
from core.exceptions import IndexingError


logger = logging.getLogger(__name__)


def generate_chunk_ids(chunks):
    """Create deterministic IDs for document chunks."""

    ids = []

    for chunk in chunks:
        source_file = chunk.metadata.get("source_file", "")
        file_type = chunk.metadata.get("file_type", "")
        page = chunk.metadata.get("page", "")
        start_index = chunk.metadata.get("start_index", "")
        content = chunk.page_content

        unique_text = (
            f"{source_file}|{file_type}|{page}|"
            f"{start_index}|{content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    return ids

    

def index_document(file_path, vectorstore):
    """Load, chunk, and index one supported document."""

    file_path = Path(file_path)

    try:
        logger.info("Starting indexing: %s", file_path.name)

        # Step 1: Load document
        documents = load_document(file_path)

        # Step 2: Split documents into chunks
        chunks = split_documents(documents)

        if not chunks:
            raise IndexingError(
                f"No text chunks generated from: {file_path.name}"
            )

        logger.info(
            "Document split into %d chunks: %s",
            len(chunks),
            file_path.name,
        )

        # Step 3: Remove previously indexed chunks for this file
        vectorstore.delete(
            where={"source_file": file_path.name}
        )

        # Step 4: Generate deterministic chunk IDs
        ids = generate_chunk_ids(chunks)

        # Step 5: Add chunks to vector database
        vectorstore.add_documents(
            documents=chunks,
            ids=ids,
        )

        logger.info(
            "Indexing completed: %s | Chunks: %d",
            file_path.name,
            len(chunks),
        )

        return {
            "file_name": file_path.name,
            "chunks": len(chunks),
            "status": "success",
        }

    except IndexingError:
        raise

    except Exception as exc:
        logger.exception("Indexing failed: %s", file_path.name)

        raise IndexingError(
            f"Failed to index '{file_path.name}': {exc}"
        ) from exc


def index_documents(file_paths, vectorstore):
    """Index multiple supported documents."""

    results = []

    for file_path in file_paths:
        result = index_document(file_path, vectorstore)
        results.append(result)

    return results


def index_pdf(pdf_path, vectorstore):
    """Backward-compatible wrapper for the existing PDF workflow."""

    pdf_path = Path(pdf_path)

    if pdf_path.suffix.lower() != ".pdf":
        raise IndexingError("Only PDF files are supported.")

    result = index_document(pdf_path, vectorstore)

    # Preserve the previous result structure for main.py
    documents = load_document(pdf_path)

    return {
        "file_name": result["file_name"],
        "pages": len(documents),
        "chunks": result["chunks"],
        "status": result["status"],
    }

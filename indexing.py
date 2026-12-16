
import logging
from pathlib import Path
import hashlib

from ingestion import load_pdf
from chunking import split_documents
from core.exceptions import IndexingError


logger = logging.getLogger(__name__)


def generate_chunk_ids(chunks):
    """Create deterministic IDs from filename, page, and chunk content."""

    ids = []

    for chunk in chunks:
        source_file = chunk.metadata.get("source_file", "")
        page = chunk.metadata.get("page", "")
        content = chunk.page_content

        unique_text = f"{source_file}|{page}|{content}"

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    return ids


def index_pdf(pdf_path, vectorstore):
    """Load, chunk, and store a PDF."""

    pdf_path = Path(pdf_path)

    try:
        logger.info("Starting indexing: %s", pdf_path.name)

        # Step 1: Load PDF
        documents = load_pdf(pdf_path)

        # Step 2: Split documents into chunks
        chunks = split_documents(documents)

        if not chunks:
            raise IndexingError(
                f"No text chunks generated from: {pdf_path.name}"
            )

        logger.info(
            "Document split into %d chunks: %s",
            len(chunks),
            pdf_path.name,
        )

        # Step 3: Remove previously indexed chunks
        vectorstore.delete(where={"source_file": pdf_path.name})

        # Step 4: Generate deterministic chunk IDs
        ids = generate_chunk_ids(chunks)

        # Step 5: Add chunks to vector database
        vectorstore.add_documents(
            documents=chunks,
            ids=ids,
        )

        logger.info(
            "Indexing completed: %s | Pages: %d | Chunks: %d",
            pdf_path.name,
            len(documents),
            len(chunks),
        )

        return {
            "file_name": pdf_path.name,
            "pages": len(documents),
            "chunks": len(chunks),
            "status": "success",
        }

    except IndexingError:
        raise

    except Exception as exc:
        logger.exception("Indexing failed: %s", pdf_path.name)

        raise IndexingError(
            f"Failed to index '{pdf_path.name}': {exc}"
        ) from exc

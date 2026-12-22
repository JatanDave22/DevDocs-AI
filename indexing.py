
import logging
import hashlib
from pathlib import Path

from ingestion import load_document
from chunking import split_documents
from document_manager import (
    load_document_registry,
    save_document_registry,
    detect_document_status,
)
from core.exceptions import IndexingError


logger = logging.getLogger(__name__)


def generate_chunk_ids(chunks, document_id, document_hash):
    """Generate deterministic IDs for document chunks."""

    ids = []

    for chunk in chunks:
        page = chunk.metadata.get("page", "")
        start_index = chunk.metadata.get("start_index", "")
        content = chunk.page_content

        unique_text = (
            f"{document_id}|{document_hash}|"
            f"{page}|{start_index}|{content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    return ids


def index_document(file_path, vectorstore):
    """Index a new or modified document."""

    file_path = Path(file_path)

    try:
        logger.info("Checking document: %s", file_path.name)

        registry = load_document_registry()

        document_status = detect_document_status(
            file_path,
            registry,
        )

        status = document_status["status"]
        document_id = document_status["document_id"]
        document_hash = document_status["document_hash"]

        logger.info(
            "Document status: %s | File: %s",
            status,
            file_path.name,
        )

        if status == "unchanged":
            return {
                "file_name": file_path.name,
                "status": "unchanged",
                "chunks": 0,
            }

        if status == "duplicate":
            return {
                "file_name": file_path.name,
                "status": "duplicate",
                "duplicate_of": document_status["duplicate_of"],
                "chunks": 0,
            }

        # Load and split the document
        documents = load_document(file_path)
        chunks = split_documents(documents)

        if not chunks:
            raise IndexingError(
                f"No text chunks generated from: {file_path.name}"
            )

        # Add document identity to every chunk
        for chunk in chunks:
            chunk.metadata["document_id"] = document_id
            chunk.metadata["document_hash"] = document_hash

        # Generate IDs for the new version
        new_chunk_ids = generate_chunk_ids(
            chunks,
            document_id,
            document_hash,
        )

        # Retrieve IDs belonging to the previous version
        existing_document = registry.get(document_id, {})
        old_chunk_ids = existing_document.get("chunk_ids", [])

        # Add the new version before removing the old version
        vectorstore.add_documents(
            documents=chunks,
            ids=new_chunk_ids,
        )

        # Remove previous chunks only after successful addition
        if old_chunk_ids:
            vectorstore.delete(ids=old_chunk_ids)

        # Update the registry
        registry[document_id] = {
            "file_name": file_path.name,
            "file_path": str(file_path.resolve()),
            "document_hash": document_hash,
            "file_type": file_path.suffix.lower().lstrip("."),
            "chunk_count": len(chunks),
            "chunk_ids": new_chunk_ids,
        }

        save_document_registry(registry)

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
        logger.exception(
            "Indexing failed: %s",
            file_path.name,
        )

        raise IndexingError(
            f"Failed to index '{file_path.name}': {exc}"
        ) from exc


def index_documents(file_paths, vectorstore):
    """Index multiple documents using incremental indexing."""

    results = []

    for file_path in file_paths:
        result = index_document(file_path, vectorstore)
        results.append(result)

    return results


def index_pdf(pdf_path, vectorstore):
    """Backward-compatible wrapper for the PDF workflow."""

    pdf_path = Path(pdf_path)

    if pdf_path.suffix.lower() != ".pdf":
        raise IndexingError(
            "Only PDF files are supported."
        )

    result = index_document(pdf_path, vectorstore)

    documents = load_document(pdf_path)

    return {
        "file_name": result["file_name"],
        "pages": len(documents),
        "chunks": result["chunks"],
        "status": result["status"],
    }

def delete_indexed_document(document_id, vectorstore):
    """Delete a document and all its indexed chunks."""

    try:
        registry = load_document_registry()

        document = registry.get(document_id)

        if not document:
            return {
                "status": "not_found",
                "document_id": document_id,
            }

        chunk_ids = document.get("chunk_ids", [])

        # Delete chunks from ChromaDB
        if chunk_ids:
            vectorstore.delete(ids=chunk_ids)

        # Delete document record from registry
        del registry[document_id]
        save_document_registry(registry)

        logger.info(
            "Deleted document: %s",
            document.get("file_name"),
        )

        return {
            "file_name": document.get("file_name"),
            "status": "deleted",
            "chunks_deleted": len(chunk_ids),
        }

    except Exception as exc:
        logger.exception(
            "Failed to delete document ID: %s",
            document_id,
        )

        raise IndexingError(
            f"Failed to delete document: {exc}"
        ) from exc

from pathlib import Path
import hashlib

from ingestion import load_pdf
from chunking import split_documents


def generate_chunk_ids(chunks):
    """Create deterministic IDs from filename, page, and chunk content."""
    ids = []

    for chunk in chunks:
        source_file = chunk.metadata.get("source_file", "")
        page = chunk.metadata.get("page", "")
        content = chunk.page_content

        unique_text = f"{source_file}|{page}|{content}"
        chunk_id = hashlib.sha256(unique_text.encode("utf-8")).hexdigest()
        ids.append(chunk_id)

    return ids


def index_pdf(pdf_path, vectorstore):
    """Load, chunk, and store a PDF. Re-indexing replaces its old chunks."""
    pdf_path = Path(pdf_path)

    documents = load_pdf(pdf_path)
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were extracted from this PDF.")

    # Remove previously indexed chunks belonging to this filename.
    # This prevents stale chunks when the same file is re-indexed.
    try:
        vectorstore.delete(where={"source_file": pdf_path.name})
    except Exception:
        # If no previous matching records exist, continue indexing.
        pass

    ids = generate_chunk_ids(chunks)

    vectorstore.add_documents(
        documents=chunks,
        ids=ids,
    )

    return {
        "file_name": pdf_path.name,
        "pages": len(documents),
        "chunks": len(chunks),
        "status": "success",
    }

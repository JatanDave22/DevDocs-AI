
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(
    documents,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
):
    """Split documents into chunks and assign chunk indices."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)

    # Assign sequential chunk indices separately for each document
    chunk_counts = {}

    for chunk in chunks:

        document_key = chunk.metadata.get(
            "document_id",
            chunk.metadata.get(
                "source_file",
                chunk.metadata.get("source", "unknown"),
            ),
        )

        chunk_index = chunk_counts.get(document_key, 0) + 1

        chunk.metadata["chunk_index"] = chunk_index
        chunk_counts[document_key] = chunk_index

    return chunks

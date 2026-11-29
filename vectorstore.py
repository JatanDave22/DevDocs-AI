from langchain_chroma import Chroma
from config import CHROMA_DIR, COLLECTION_NAME


def create_vectorstore(embedding_model):
    """Connect to (or create) the persistent Chroma collection."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DIR),
    )

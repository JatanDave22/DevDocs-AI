from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = PROJECT_DIR / "chroma_db"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "devdocs_collection"

RETRIEVAL_K = 3

LLM_MODEL_NAME = "openai/gpt-oss-20b"
LLM_TEMPERATURE = 0

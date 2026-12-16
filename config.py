import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

# Directories
DATA_DIR = PROJECT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = PROJECT_DIR / "chroma_db"

# Chunking configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

# Embedding configuration
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Vector database configuration
COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "devdocs_collection"
)

# Retrieval configuration
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", 3))

# LLM configuration
LLM_MODEL_NAME = os.getenv(
    "LLM_MODEL_NAME",
    "openai/gpt-oss-20b"
)

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0))


# Configuration validation
if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than 0")

if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")

if RETRIEVAL_K <= 0:
    raise ValueError("RETRIEVAL_K must be greater than 0")

if not 0 <= LLM_TEMPERATURE <= 2:
    raise ValueError("LLM_TEMPERATURE must be between 0 and 2")

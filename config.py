import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")


# --------------------------------------------------
# Directories
# --------------------------------------------------

DATA_DIR = PROJECT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = PROJECT_DIR / "chroma_db"

DOCUMENT_REGISTRY_PATH = DATA_DIR / "document_registry.json"


# --------------------------------------------------
# Chunking configuration
# --------------------------------------------------

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))


# --------------------------------------------------
# Embedding configuration
# --------------------------------------------------

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Number of texts processed in one embedding batch
EMBEDDING_BATCH_SIZE = int(
    os.getenv("EMBEDDING_BATCH_SIZE", 32)
)


# --------------------------------------------------
# Vector database configuration
# --------------------------------------------------

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "devdocs_collection"
)


# --------------------------------------------------
# Retrieval configuration
# --------------------------------------------------

# Number of final chunks passed to the LLM
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", 4))

# Number of candidate chunks retrieved by each search method
CANDIDATE_K = int(os.getenv("CANDIDATE_K", 20))

# Reciprocal Rank Fusion constant
RRF_CONSTANT = int(os.getenv("RRF_CONSTANT", 60))

# Cross-encoder reranking model
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# --------------------------------------------------
# LLM configuration
# --------------------------------------------------

LLM_MODEL_NAME = os.getenv(
    "LLM_MODEL_NAME",
    "openai/gpt-oss-20b"
)

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0))

# Enable or disable LLM streaming
STREAMING_ENABLED = (
    os.getenv("STREAMING_ENABLED", "true").lower()
    in ("true", "1", "yes")
)


# --------------------------------------------------
# Evaluation configuration
# --------------------------------------------------

# Enable or disable RAG evaluation
EVALUATION_ENABLED = (
    os.getenv("EVALUATION_ENABLED", "true").lower()
    in ("true", "1", "yes")
)

MAX_CONTEXT_TOKENS = int(
    os.getenv("MAX_CONTEXT_TOKENS", "4000")
)


# --------------------------------------------------
# Configuration validation
# --------------------------------------------------

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than 0")

if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE"
    )

if EMBEDDING_BATCH_SIZE <= 0:
    raise ValueError(
        "EMBEDDING_BATCH_SIZE must be greater than 0"
    )

if RETRIEVAL_K <= 0:
    raise ValueError("RETRIEVAL_K must be greater than 0")

if CANDIDATE_K < RETRIEVAL_K:
    raise ValueError(
        "CANDIDATE_K must be greater than or equal to RETRIEVAL_K"
    )

if RRF_CONSTANT <= 0:
    raise ValueError("RRF_CONSTANT must be greater than 0")

if not RERANKER_MODEL_NAME.strip():
    raise ValueError("RERANKER_MODEL_NAME cannot be empty")

if not LLM_MODEL_NAME.strip():
    raise ValueError("LLM_MODEL_NAME cannot be empty")

if not 0 <= LLM_TEMPERATURE <= 2:
    raise ValueError("LLM_TEMPERATURE must be between 0 and 2")
from langchain_huggingface import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL_NAME


def load_embedding_model():
    """Load the local HuggingFace sentence embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

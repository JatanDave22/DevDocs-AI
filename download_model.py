from sentence_transformers import SentenceTransformer
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_PATH = Path("models/embedding_model")

print("Downloading embedding model...")

model = SentenceTransformer(MODEL_NAME)

model.save(str(MODEL_PATH))

print(f"Model saved successfully at: {MODEL_PATH.resolve()}")
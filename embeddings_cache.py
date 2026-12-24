import hashlib
import json
import logging
import sqlite3

from pathlib import Path

from langchain_core.embeddings import Embeddings
from config import PROJECT_DIR


logger = logging.getLogger(__name__)

CACHE_PATH = PROJECT_DIR / "cache" / "embeddings_cache.db"


class CachedEmbeddings(Embeddings):

    def __init__(
        self,
        embedding_model,
        model_name,
        cache_path=CACHE_PATH,
    ):
        self.embedding_model = embedding_model
        self.model_name = model_name
        self.cache_path = Path(cache_path)

        self.cache_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_cache()

    def _initialize_cache(self):
        """Create the embedding cache table if it doesn't exist."""

        with sqlite3.connect(self.cache_path) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    embedding TEXT NOT NULL
                )
            """)

    def _generate_key(self, text, embedding_type):
        """Generate a unique cache key for text and model."""

        unique_text = (
            f"{self.model_name}|{embedding_type}|{text}"
        )

        return hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

    def _get_embedding(self, cache_key):
        """Retrieve an embedding from the cache."""

        with sqlite3.connect(self.cache_path) as connection:
            result = connection.execute(
                "SELECT embedding FROM embeddings WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()

        if result:
            return json.loads(result[0])

        return None

    def _store_embeddings(self, cache_entries):
        """Store multiple embeddings in the cache."""

        if not cache_entries:
            return

        serialized_entries = [
            (
                key,
                json.dumps([float(value) for value in embedding]),
            )
            for key, embedding in cache_entries
        ]

        with sqlite3.connect(self.cache_path) as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO embeddings
                (cache_key, embedding)
                VALUES (?, ?)
                """,
                serialized_entries,
            )

    def embed_documents(self, texts):
        """Generate or reuse embeddings for multiple documents."""

        if not texts:
            return []

        results = {}
        missing_texts = {}
        cache_hits = 0

        # Check the cache using a single database connection
        with sqlite3.connect(self.cache_path) as connection:

            for text in texts:

                cache_key = self._generate_key(
                    text,
                    "document",
                )

                # Avoid processing duplicate texts
                if cache_key in results or cache_key in missing_texts:
                    cache_hits += 1
                    continue

                cached_embedding = connection.execute(
                    """
                    SELECT embedding
                    FROM embeddings
                    WHERE cache_key = ?
                    """,
                    (cache_key,),
                ).fetchone()

                if cached_embedding is not None:
                    results[cache_key] = json.loads(
                        cached_embedding[0]
                    )
                    cache_hits += 1

                else:
                    missing_texts[cache_key] = text

        # Generate embeddings only for cache misses
        if missing_texts:

            new_embeddings = self.embedding_model.embed_documents(
                list(missing_texts.values())
            )

            if len(new_embeddings) != len(missing_texts):
                raise ValueError(
                    "Number of generated embeddings does not match "
                    "number of missing texts."
                )

            cache_entries = []

            for cache_key, embedding in zip(
                missing_texts.keys(),
                new_embeddings,
            ):
                embedding = [
                    float(value) for value in embedding
                ]

                results[cache_key] = embedding
                cache_entries.append((cache_key, embedding))

            self._store_embeddings(cache_entries)

        logger.info(
            "Embedding cache | Hits: %d | Misses: %d",
            cache_hits,
            len(missing_texts),
        )

        # Return embeddings in the original input order
        return [
            results[self._generate_key(text, "document")]
            for text in texts
        ]

    def embed_query(self, text):
        """Generate or reuse an embedding for a query."""

        cache_key = self._generate_key(text, "query")

        cached_embedding = self._get_embedding(cache_key)

        if cached_embedding is not None:
            logger.info("Query embedding cache hit")
            return cached_embedding

        logger.info("Query embedding cache miss")

        embedding = self.embedding_model.embed_query(text)

        embedding = [
            float(value) for value in embedding
        ]

        self._store_embeddings([
            (cache_key, embedding)
        ])

        return embedding
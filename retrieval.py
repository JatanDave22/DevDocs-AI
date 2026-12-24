
import logging
import hashlib
import re

from collections import defaultdict

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import (
    RETRIEVAL_K,
    CANDIDATE_K,
    RRF_CONSTANT,
    RERANKER_MODEL_NAME,
)

from core.exceptions import RetrievalError


logger = logging.getLogger(__name__)


class AdvancedRetriever:

    def __init__(
        self,
        vectorstore,
        llm,
        k=RETRIEVAL_K,
        candidate_k=CANDIDATE_K,
        metadata_filter=None,
    ):
        self.vectorstore = vectorstore
        self.llm = llm
        self.k = k
        self.candidate_k = candidate_k
        self.metadata_filter = metadata_filter

        self.reranker = None

        # Load documents from ChromaDB for BM25
        stored_data = self.vectorstore.get(
            include=["documents", "metadatas"]
        )

        self.documents = [
            Document(
                page_content=content,
                metadata=metadata or {},
            )
            for content, metadata in zip(
                stored_data.get("documents") or [],
                stored_data.get("metadatas") or [],
            )
            if content
        ]

        # Create BM25 keyword retriever
        self.bm25 = None

        if self.documents:
            tokenized_documents = [
                re.findall(r"\b\w+\b", doc.page_content.lower())
                for doc in self.documents
            ]

            self.bm25 = BM25Okapi(tokenized_documents)

        logger.info(
            "Advanced retriever initialized | Chunks: %d",
            len(self.documents),
        )

    def invoke(self, query, config=None, **kwargs):
        """Run the complete retrieval pipeline."""

        try:
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Query must be a non-empty string")

            if not self.documents:
                return []

            metadata_filter = kwargs.get(
                "filter",
                self.metadata_filter,
            )

            # 1. Query rewriting
            prompt = f"""
You are a query rewriting assistant for DevDocs AI,
a technical documentation RAG system.

Rewrite the user's question into a concise, clear,
retrieval-friendly search query.

Follow these rules:

1. Preserve the original intent and meaning of the question.
2. Preserve all important technical terms, names, identifiers,
   API endpoints, database tables, column names, error codes,
   configuration variables, and values.
3. Identify the main concepts and important entities.
4. Include relevant synonyms or alternative technical expressions
   when they may improve retrieval.
5. Remove unnecessary conversational wording and redundant phrases.
6. Do not introduce new requirements, assumptions, technical details,
   or information that the user did not mention.
7. Do not attempt to answer the question.
8. Do not turn a specific question into an overly broad query.
9. Keep the rewritten query concise while retaining all important information.
10. If the original question is already clear and suitable for retrieval,
    return it unchanged.
11. Never replace exact technical identifiers, API names, variable names,
    error codes, or endpoint paths with approximate synonyms.
    You may add alternative terms alongside them, but must preserve
    the original identifiers.

Return ONLY the rewritten query.
Do not include explanations, labels, or additional text.

User question:
{query}
"""

            try:
                rewritten_query = self.llm.invoke(prompt).content.strip()

                if not rewritten_query:
                    rewritten_query = query

            except Exception:
                logger.exception("Query rewriting failed")
                rewritten_query = query

            # 2. Semantic search
            semantic_results = self.vectorstore.similarity_search(
                query,
                k=self.candidate_k,
                filter=metadata_filter,
            )

            if rewritten_query.lower() != query.lower():
                semantic_results += self.vectorstore.similarity_search(
                    rewritten_query,
                    k=self.candidate_k,
                    filter=metadata_filter,
                )

            # 3. BM25 keyword search
            keyword_results = []

            if self.bm25:
                query_tokens = re.findall(
                    r"\b\w+\b",
                    query.lower(),
                )

                scores = self.bm25.get_scores(query_tokens)

                keyword_results = [
                    self.documents[i]
                    for i in sorted(
                        range(len(scores)),
                        key=lambda i: scores[i],
                        reverse=True,
                    )
                    if not metadata_filter or all(
                        self.documents[i].metadata.get(key) == value
                        for key, value in metadata_filter.items()
                    )
                ][:self.candidate_k]

            # 4. Reciprocal Rank Fusion
            scores = defaultdict(float)
            unique_documents = {}

            for result_list in [
                semantic_results,
                keyword_results,
            ]:
                for rank, document in enumerate(result_list, start=1):
                    metadata = document.metadata

                    key = hashlib.sha256(
                        (
                            f"{metadata.get('document_id', '')}|"
                            f"{metadata.get('page', '')}|"
                            f"{metadata.get('start_index', '')}|"
                            f"{document.page_content}"
                        ).encode("utf-8")
                    ).hexdigest()

                    scores[key] += 1 / (RRF_CONSTANT + rank)
                    unique_documents[key] = document

            fused_results = [
                unique_documents[key]
                for key in sorted(
                    scores,
                    key=scores.get,
                    reverse=True,
                )
            ]

            if not fused_results:
                return []

            # 5. Cross-encoder reranking
            if self.reranker is None:
                self.reranker = CrossEncoder(RERANKER_MODEL_NAME)

            pairs = [
                (query, document.page_content)
                for document in fused_results
            ]

            rerank_scores = self.reranker.predict(
            pairs,
            show_progress_bar=False,
            )

            reranked_results = [
                document
                for document, score in sorted(
                    zip(fused_results, rerank_scores),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ]

            # 6. Select final documents
            selected_documents = reranked_results[:self.k]

            logger.info(
                "Retrieval completed | Retrieved: %d",
                len(selected_documents),
            )

            return selected_documents

        except RetrievalError:
            raise

        except Exception as exc:
            logger.exception("Advanced retrieval failed")
            raise RetrievalError(
                f"Could not retrieve documents: {exc}"
            ) from exc


def create_retriever(
    vectorstore,
    llm,
    k=RETRIEVAL_K,
    candidate_k=CANDIDATE_K,
    metadata_filter=None,
):
    """Create the advanced retriever."""

    try:
        if k <= 0:
            raise ValueError("k must be greater than 0")

        if candidate_k < k:
            raise ValueError(
                "candidate_k must be greater than or equal to k"
            )

        return AdvancedRetriever(
            vectorstore=vectorstore,
            llm=llm,
            k=k,
            candidate_k=candidate_k,
            metadata_filter=metadata_filter,
        )

    except Exception as exc:
        logger.exception("Failed to create retriever")
        raise RetrievalError(
            f"Could not create retriever: {exc}"
        ) from exc


def retrieve_documents(retriever, query, metadata_filter=None):
    """Retrieve documents."""

    try:
        if metadata_filter is not None:
            return retriever.invoke(query, filter=metadata_filter)

        return retriever.invoke(query)

    except RetrievalError:
        raise

    except Exception as exc:
        logger.exception("Document retrieval failed")
        raise RetrievalError(
            f"Could not retrieve documents: {exc}"
        ) from exc

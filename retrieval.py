
import logging

from config import RETRIEVAL_K
from core.exceptions import RetrievalError


logger = logging.getLogger(__name__)


def create_retriever(vectorstore, k=RETRIEVAL_K):
    """Create a LangChain Retriever using similarity search."""

    try:
        logger.info("Creating retriever with k=%d", k)

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

        logger.info("Retriever created successfully")

        return retriever

    except Exception as exc:
        logger.exception("Failed to create retriever")

        raise RetrievalError(
            f"Could not create retriever: {exc}"
        ) from exc


def retrieve_documents(retriever, query):
    """Retrieve document chunks relevant to a question."""

    try:
        documents = retriever.invoke(query)

        logger.info(
            "Retrieved %d document chunks",
            len(documents),
        )

        return documents

    except Exception as exc:
        logger.exception("Document retrieval failed")

        raise RetrievalError(
            f"Could not retrieve documents: {exc}"
        ) from exc

from config import RETRIEVAL_K


def create_retriever(vectorstore, k=RETRIEVAL_K):
    """Create a LangChain Retriever using similarity search."""
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve_documents(retriever, query):
    """Retrieve document chunks relevant to a question."""
    return retriever.invoke(query)

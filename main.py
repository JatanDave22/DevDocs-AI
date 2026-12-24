
from pathlib import Path
import shutil
import logging

from langchain_groq import ChatGroq

from config import (
    PROJECT_DIR,
    DOCUMENTS_DIR,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    STREAMING_ENABLED,
)

from embeddings import load_embedding_model
from vectorstore import create_vectorstore
from retrieval import create_retriever
from rag import create_prompt, ask_question

from indexing import (
    index_documents,
    delete_indexed_document,
)

from document_manager import load_document_registry

from core.logging_config import setup_logging


# Initialize logging
setup_logging()
logger = logging.getLogger(__name__)


# --------------------------------------------------
# RAG initialization
# --------------------------------------------------

def initialize_rag():
    """Initialize all components required by the RAG pipeline."""

    logger.info("Loading embedding model")
    embedding_model = load_embedding_model()

    logger.info("Connecting to vector database")
    vectorstore = create_vectorstore(embedding_model)

    logger.info("Initializing Groq LLM")
    llm = ChatGroq(
        model=LLM_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
    )

    logger.info("Initializing advanced retriever")
    retriever = create_retriever(
        vectorstore=vectorstore,
        llm=llm,
    )

    prompt_template = create_prompt()

    logger.info("RAG components initialized successfully")

    return embedding_model, vectorstore, retriever, llm, prompt_template


# --------------------------------------------------
# Retriever refresh
# --------------------------------------------------

def refresh_retriever(vectorstore, llm):
    """
    Rebuild the retriever after the vector database changes.

    This refreshes the BM25 document snapshot used by hybrid retrieval.
    """

    logger.info("Refreshing advanced retriever")

    return create_retriever(
        vectorstore=vectorstore,
        llm=llm,
    )


# --------------------------------------------------
# Document selection
# --------------------------------------------------

def choose_documents():
    """Get multiple document paths from the terminal."""

    print("\nEnter the full paths of documents.")
    print("Separate multiple paths using commas.")
    print("Supported formats: PDF, TXT, MD")

    user_paths = input(
        "\nDocument paths (or press Enter to cancel): "
    ).strip()

    if not user_paths:
        return []

    return [
        Path(path.strip().strip('"').strip("'"))
        for path in user_paths.split(",")
        if path.strip()
    ]


# --------------------------------------------------
# Add / index documents
# --------------------------------------------------

def add_documents(vectorstore):
    """Copy and index multiple supported documents."""

    print("\n========== Upload / Add Documents ==========")

    selected_files = choose_documents()

    if not selected_files:
        print("No documents selected.")
        return False

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    documents_to_index = []

    for selected_file in selected_files:

        if not selected_file.exists() or not selected_file.is_file():
            print(f"Skipping invalid file: {selected_file}")
            logger.warning("Invalid file selected: %s", selected_file)
            continue

        if selected_file.suffix.lower() not in {".pdf", ".txt", ".md"}:
            print(f"Skipping unsupported file: {selected_file.name}")
            continue

        destination = DOCUMENTS_DIR / selected_file.name

        try:
            if selected_file.resolve() != destination.resolve():
                shutil.copy2(selected_file, destination)

            documents_to_index.append(destination)

        except Exception:
            logger.exception(
                "Failed to copy document: %s",
                selected_file.name,
            )
            print(f"Failed to copy: {selected_file.name}")

    if not documents_to_index:
        print("No valid documents available for indexing.")
        return False

    print(f"\nSelected {len(documents_to_index)} document(s).")
    print("Starting indexing...")

    try:
        results = index_documents(
            documents_to_index,
            vectorstore,
        )

        print("\n========== Indexing Results ==========")

        for result in results:
            print(f"\nFile:   {result['file_name']}")
            print(f"Chunks: {result['chunks']}")
            print(f"Status: {result['status']}")

            if result["status"] == "duplicate":
                print(f"Duplicate of: {result['duplicate_of']}")

        logger.info(
            "Completed indexing operation for %d documents",
            len(results),
        )

        return True

    except Exception:
        logger.exception("Multi-document indexing failed")
        print("\nAn error occurred during document indexing.")
        return False


# --------------------------------------------------
# View indexed documents
# --------------------------------------------------

def view_indexed_documents():
    """Display all documents currently registered as indexed."""

    print("\n========== Indexed Documents ==========")

    try:
        registry = load_document_registry()

        if not registry:
            print("No indexed documents found.")
            return

        for index, (document_id, details) in enumerate(
            registry.items(),
            start=1,
        ):
            print(f"\n{index}. {details.get('file_name', 'Unknown')}")
            print(f"   Format: {details.get('file_type', 'Unknown')}")
            print(f"   Chunks: {details.get('chunk_count', 0)}")
            print(f"   Document ID: {document_id[:12]}...")

        print(f"\nTotal indexed documents: {len(registry)}")

    except Exception:
        logger.exception("Failed to load document registry")
        print("Could not retrieve indexed documents.")


# --------------------------------------------------
# Delete indexed document
# --------------------------------------------------

def delete_document(vectorstore):
    """Allow the user to delete an indexed document."""

    print("\n========== Delete Indexed Document ==========")

    try:
        registry = load_document_registry()

        if not registry:
            print("No indexed documents available for deletion.")
            return False

        documents = list(registry.items())

        for index, (document_id, details) in enumerate(
            documents,
            start=1,
        ):
            print(
                f"{index}. {details.get('file_name', 'Unknown')} "
                f"({details.get('chunk_count', 0)} chunks)"
            )

        choice = input(
            "\nEnter the document number to delete "
            "(or 0 to cancel): "
        ).strip()

        if not choice.isdigit():
            print("Invalid input.")
            return False

        choice = int(choice)

        if choice == 0:
            print("Deletion cancelled.")
            return False

        if choice < 1 or choice > len(documents):
            print("Invalid document number.")
            return False

        document_id, details = documents[choice - 1]
        filename = details.get("file_name", "Unknown")

        confirmation = input(
            f"\nAre you sure you want to delete '{filename}'? (y/n): "
        ).strip().lower()

        if confirmation != "y":
            print("Deletion cancelled.")
            return False

        result = delete_indexed_document(
            document_id,
            vectorstore,
        )

        if result["status"] == "deleted":
            print(f"\nSuccessfully deleted: {filename}")
            print(f"Chunks deleted: {result['chunks_deleted']}")

            logger.info(
                "Document deleted through management menu: %s",
                filename,
            )

            return True

        print("Document was not found.")
        return False

    except Exception:
        logger.exception("Document deletion failed")
        print("\nAn error occurred while deleting the document.")
        return False


# --------------------------------------------------
# Display sources
# --------------------------------------------------

def display_sources(sources):
    """Display sources returned by the RAG pipeline."""

    if not sources:
        print("No sources returned.")
        return

    print("\nSources:")

    for source in sources:
        reference = source.get(
            "reference",
            f"Page {source.get('page', 'Unknown')}",
        )

        print(f"- {source['source']} | {reference}")


# --------------------------------------------------
# Display evaluation results
# --------------------------------------------------

def display_evaluation(evaluation):
    """Display retrieval, answer relevance and faithfulness results."""

    print("\n========== Evaluation Results ==========")

    if evaluation is None:
        print("Evaluation was disabled or could not be performed.")
        return

    # Retrieval relevance

    retrieval = evaluation.get("retrieval_relevance")

    print("\n1. Retrieval Relevance")

    if retrieval is None:
        print("   Not available.")

    elif retrieval.get("relevance_score") is None:
        print("   Evaluation failed.")

    else:
        print(
            f"   Score: {retrieval['relevance_score']}%"
        )
        print(
            f"   Relevant chunks: "
            f"{retrieval['relevant_chunks']}/"
            f"{retrieval['total_chunks']}"
        )

    # Answer relevance

    answer_relevance = evaluation.get("answer_relevance")

    print("\n2. Answer Relevance")

    if answer_relevance is None:
        print("   Not available.")

    elif answer_relevance.get("score") is None:
        print("   Evaluation failed.")

    else:
        print(f"   Score: {answer_relevance['score']}/100")
        print(f"   Reason: {answer_relevance['reason']}")

        missing_aspects = answer_relevance.get(
            "missing_aspects", []
        )

        if missing_aspects:
            print("   Missing aspects:")

            for aspect in missing_aspects:
                print(f"   - {aspect}")

        else:
            print("   No important missing aspects identified.")

    # Faithfulness

    faithfulness = evaluation.get("faithfulness")

    print("\n3. Faithfulness")

    if faithfulness is None:
        print("   Not available.")

    elif faithfulness.get("score") is None:
        print("   Evaluation failed.")

    else:
        print(f"   Score: {faithfulness['score']}/100")
        print(f"   Reason: {faithfulness['reason']}")

        unsupported_claims = faithfulness.get(
            "unsupported_claims", []
        )

        if unsupported_claims:
            print("   Unsupported claims:")

            for claim in unsupported_claims:
                print(f"\n   - Claim: {claim['claim']}")
                print(
                    f"     Supporting chunks: "
                    f"{claim['supporting_chunks']}"
                )
                print(
                    f"     Explanation: {claim['explanation']}"
                )

        else:
            print("   No unsupported claims identified.")

    print("\n========================================")


# --------------------------------------------------
# Streaming callback
# --------------------------------------------------

def display_streamed_token(token):
    """Print each generated LLM text chunk immediately."""

    print(token, end="", flush=True)


# --------------------------------------------------
# Main application
# --------------------------------------------------

def main():

    env_file = PROJECT_DIR / ".env"

    if not env_file.exists():
        logger.warning(
            ".env file not found. GROQ_API_KEY may not be configured."
        )
        print(
            "Warning: .env file not found. "
            "Make sure GROQ_API_KEY is configured."
        )

    try:
        (
            _,
            vectorstore,
            retriever,
            llm,
            prompt_template,
        ) = initialize_rag()

    except Exception:
        logger.exception("Application initialization failed")
        print("\nInitialization failed.")
        print("\nCheck your dependencies and .env configuration.")
        return

    print("\n========================================")
    print("             DevDocs AI")
    print("========================================")

    while True:

        print("\nChoose an option:")
        print("1. Ask a question")
        print("2. Add / index documents")
        print("3. View indexed documents")
        print("4. Delete an indexed document")
        print("5. Exit")

        choice = input("\nYour choice: ").strip()

        if choice == "1":

            query = input("\nEnter your question: ")

            logger.info("Processing user question")

            try:
                print("\n========== Answer ==========")

                # Track whether any streamed tokens were displayed
                streaming_state = {"started": False}

                def stream_callback(token):
                    streaming_state["started"] = True
                    display_streamed_token(token)

                result = ask_question(
                    query=query,
                    retriever=retriever,
                    llm=llm,
                    prompt_template=prompt_template,
                    stream_callback=(
                        stream_callback if STREAMING_ENABLED else None
                    ),
                )

                # Print the complete answer only when no tokens were streamed.
                # This also handles empty queries and retrieval failures.
                if not streaming_state["started"]:
                    print(result["answer"])
                else:
                    print()

                display_sources(result["sources"])

                display_evaluation(
                    result.get("evaluation")
                )

            except Exception:
                logger.exception("Question processing failed")
                print("\nAn error occurred while processing your question.")

        elif choice == "2":

            indexing_completed = add_documents(vectorstore)

            if indexing_completed:
                try:
                    retriever = refresh_retriever(vectorstore, llm)
                    print("\nRetriever refreshed successfully.")

                except Exception:
                    logger.exception("Failed to refresh retriever")
                    print(
                        "\nDocuments were processed, but the retriever "
                        "could not be refreshed. Restart the application "
                        "before asking questions."
                    )

        elif choice == "3":

            view_indexed_documents()

        elif choice == "4":

            deletion_completed = delete_document(vectorstore)

            if deletion_completed:
                try:
                    retriever = refresh_retriever(vectorstore, llm)
                    print("\nRetriever refreshed successfully.")

                except Exception:
                    logger.exception("Failed to refresh retriever")
                    print(
                        "\nDocument deletion completed, but the retriever "
                        "could not be refreshed. Restart the application "
                        "before asking questions."
                    )

        elif choice == "5":

            logger.info("User exited DevDocs AI")
            print("\nThank you for using DevDocs AI!")
            break

        else:

            logger.warning("Invalid menu choice entered")
            print("\nInvalid choice. Please select 1, 2, 3, 4, or 5.")


if __name__ == "__main__":
    main()

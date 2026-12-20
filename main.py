
from pathlib import Path
import shutil
import logging

from langchain_groq import ChatGroq

from config import (
    DOCUMENTS_DIR,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
)
from embeddings import load_embedding_model
from vectorstore import create_vectorstore
from retrieval import create_retriever
from rag import create_prompt, ask_question
from indexing import index_documents

from core.logging_config import setup_logging


# Initialize logging
setup_logging()
logger = logging.getLogger(__name__)


def initialize_rag():
    """Initialize the embedding model, vector store, retriever, and LLM."""

    logger.info("Loading embedding model")
    embedding_model = load_embedding_model()

    logger.info("Connecting to vector database")
    vectorstore = create_vectorstore(embedding_model)

    retriever = create_retriever(vectorstore)

    logger.info("Initializing Groq LLM")
    llm = ChatGroq(
        model=LLM_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
    )

    prompt_template = create_prompt()

    logger.info("RAG components initialized successfully")

    return embedding_model, vectorstore, retriever, llm, prompt_template


def choose_documents():
    """Open a file picker to select multiple supported documents."""

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)

        selected_files = filedialog.askopenfilenames(
            title="Select documents to index",
            filetypes=[
                ("Supported documents", "*.pdf *.txt *.md"),
                ("PDF files", "*.pdf"),
                ("Text files", "*.txt"),
                ("Markdown files", "*.md"),
                ("All files", "*.*"),
            ],
        )

        root.destroy()

        if selected_files:
            return [Path(file) for file in selected_files]

    except Exception:
        logger.warning(
            "File picker unavailable. Falling back to manual file paths.",
            exc_info=True,
        )

    user_paths = input(
        "\nEnter document paths separated by commas "
        "(or press Enter to cancel): "
    ).strip()

    if not user_paths:
        return []

    return [
        Path(path.strip().strip('"'))
        for path in user_paths.split(",")
        if path.strip()
    ]


def add_documents(vectorstore):
    """Copy and index multiple supported documents."""

    print("\n========== Upload / Add Documents ==========")

    selected_files = choose_documents()

    if not selected_files:
        print("No documents selected.")
        return

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    documents_to_index = []

    # Validate and copy selected documents
    for selected_file in selected_files:

        if not selected_file.exists() or not selected_file.is_file():
            print(f"Skipping invalid file: {selected_file}")
            logger.warning("Invalid file selected: %s", selected_file)
            continue

        if selected_file.suffix.lower() not in {".pdf", ".txt", ".md"}:
            print(f"Skipping unsupported file: {selected_file.name}")
            logger.warning(
                "Unsupported document format: %s",
                selected_file.suffix,
            )
            continue

        destination = DOCUMENTS_DIR / selected_file.name

        try:
            # Avoid copying a file onto itself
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
        return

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

        logger.info(
            "Completed indexing operation for %d documents",
            len(results),
        )

    except Exception:
        logger.exception("Multi-document indexing failed")
        print("\nAn error occurred during document indexing.")



def display_sources(sources):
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



def main():

    if not Path(".env").exists():
        logger.warning(
            ".env file not found. GROQ_API_KEY may not be configured."
        )
        print(
            "Warning: .env file not found. "
            "Make sure GROQ_API_KEY is configured."
        )

    try:
        _, vectorstore, retriever, llm, prompt_template = initialize_rag()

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
        print("3. Exit")

        choice = input("\nYour choice: ").strip()

        if choice == "1":

            query = input("\nEnter your question: ")

            logger.info("Processing user question")

            result = ask_question(
                query=query,
                retriever=retriever,
                llm=llm,
                prompt_template=prompt_template,
            )

            print("\n========== Answer ==========")
            print(result["answer"])

            display_sources(result["sources"])

        elif choice == "2":

            add_documents(vectorstore)

            # Refresh retriever after indexing
            retriever = create_retriever(vectorstore)

        elif choice == "3":

            logger.info("User exited DevDocs AI")
            print("\nThank you for using DevDocs AI!")
            break

        else:

            logger.warning("Invalid menu choice entered")
            print("\nInvalid choice. Please select 1, 2, or 3.")


if __name__ == "__main__":
    main()

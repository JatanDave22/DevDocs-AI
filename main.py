
from pathlib import Path
import shutil
import logging

from dotenv import load_dotenv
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
from indexing import index_pdf

from core.logging_config import setup_logging


# Initialize logging
setup_logging()
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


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


def choose_pdf():
    """Open a local file picker; fall back to asking for a file path."""

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)

        selected_file = filedialog.askopenfilename(
            title="Select a PDF to index",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
        )

        root.destroy()

        if selected_file:
            return Path(selected_file)

    except Exception:
        logger.warning(
            "File picker unavailable. Falling back to manual file path.",
            exc_info=True
        )

    user_path = input(
        "\nEnter the full path to your PDF (or press Enter to cancel): "
    ).strip().strip('"')

    if not user_path:
        return None

    return Path(user_path)


def add_document(vectorstore):
    print("\n========== Upload / Add Document ==========")

    selected_pdf = choose_pdf()

    if selected_pdf is None:
        print("No file selected.")
        return

    if not selected_pdf.exists():
        print("The selected file does not exist.")
        logger.warning("Selected document does not exist: %s", selected_pdf)
        return

    if selected_pdf.suffix.lower() != ".pdf":
        print("Please select a PDF file.")
        logger.warning("Unsupported document format: %s", selected_pdf.suffix)
        return

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    destination = DOCUMENTS_DIR / selected_pdf.name

    # Copy the user's selected file into the project's documents folder.
    # If source and destination are already the same, do nothing.
    try:
        if selected_pdf.resolve() != destination.resolve():
            shutil.copy2(selected_pdf, destination)

    except shutil.SameFileError:
        pass

    logger.info("Selected document: %s", selected_pdf.name)

    print(f"\nSelected: {selected_pdf.name}")
    print("Indexing document. This may take a while for the first PDF...")

    try:
        result = index_pdf(destination, vectorstore)

        logger.info(
            "Document indexed successfully: %s | Pages: %s | Chunks: %s",
            result["file_name"],
            result["pages"],
            result["chunks"],
        )

        print("\n========== Indexing Complete ==========")
        print(f"File:   {result['file_name']}")
        print(f"Pages:  {result['pages']}")
        print(f"Chunks: {result['chunks']}")
        print(f"Status: {result['status']}")

    except Exception as exc:
        logger.exception("Document indexing failed")
        print(f"\nIndexing failed: {exc}")


def display_sources(sources):
    if not sources:
        print("No sources returned.")
        return

    print("\nSources:")
    for source in sources:
        print(f"- {source['source']} | Page {source['page']}")


def main():

    if not Path(".env").exists():
        logger.warning(".env file not found. GROQ_API_KEY may not be configured.")
        print("Warning: .env file not found. Make sure GROQ_API_KEY is configured.")

    try:
        _, vectorstore, retriever, llm, prompt_template = initialize_rag()

    except Exception as exc:
        logger.exception("Application initialization failed")
        print(f"\nInitialization failed: {exc}")
        print("\nCheck your dependencies and .env configuration.")
        return

    print("\n========================================")
    print("             DevDocs AI")
    print("========================================")

    while True:
        print("\nChoose an option:")
        print("1. Ask a question")
        print("2. Add / index a PDF")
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
            add_document(vectorstore)

            # Refresh retriever after indexing so the next question
            # searches the updated collection.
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

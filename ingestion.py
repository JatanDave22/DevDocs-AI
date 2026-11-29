from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path):
    """Load a PDF and return LangChain Document objects."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    # Add a stable filename field to each page's metadata.
    for document in documents:
        document.metadata["source_file"] = file_path.name

    return documents

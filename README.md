# DevDocs AI — Basic RAG

A modular Retrieval-Augmented Generation (RAG) application that lets you index PDF technical documentation and ask questions grounded in those documents.

## Features

- Select a PDF from your computer using a file picker
- PDF ingestion using PyPDF
- Recursive character text chunking
- Local HuggingFace embeddings (`all-MiniLM-L6-v2`)
- Persistent Chroma vector database
- LangChain Retriever abstraction
- Groq LLM answers
- Page-level source information
- Re-indexing a document replaces its previous chunks
- Modular Python code

## Project structure

```text
DevDocs_AI/
├── main.py
├── config.py
├── ingestion.py
├── chunking.py
├── embeddings.py
├── vectorstore.py
├── retrieval.py
├── rag.py
├── indexing.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── documents/
└── chroma_db/
```

## Requirements

- Python 3.10–3.12 recommended
- A Groq API key

## Setup in Windows / Antigravity / VS Code terminal

### 1. Open the project folder

Open the `DevDocs_AI` folder in your IDE.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it in Windows:

```bash
.venv\\Scripts\\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the API key

Copy `.env.example` to `.env`.

Put your Groq API key in `.env`:

```env
GROQ_API_KEY=your_actual_api_key
```

Never commit `.env` to GitHub.

### 5. Run the application

```bash
python main.py
```

The first startup downloads the embedding model. This may take a few minutes.

## Usage

The menu offers:

1. **Ask a question** — searches indexed document chunks and generates a grounded response.
2. **Add / index a PDF** — opens a file picker. Select a PDF, and the application extracts text, chunks it, embeds it, and stores it in Chroma.
3. **Exit**

If the file picker is unavailable, the application asks for the PDF's full path.

## Data persistence

- PDFs selected for indexing are copied into `data/documents/`.
- Chroma's persistent database is stored in `chroma_db/`.
- Both folders are local to this project.
- The database is excluded from Git because it can be recreated by indexing documents.

## Current retrieval method

Baseline semantic similarity retrieval using the LangChain Retriever interface:

```python
vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)
```

Advanced retrieval (hybrid search, reranking, query rewriting, MMR, etc.) is planned for later versions.

## Troubleshooting

### Groq API key error
Check that `.env` exists in the project root and contains `GROQ_API_KEY`.

### Import errors
Activate the virtual environment and reinstall:

```bash
pip install -r requirements.txt
```

### PDF has no extracted text
Some PDFs are scanned images. This baseline uses text extraction and does not yet include OCR.

### Chroma database issues
Close the application before manually deleting the `chroma_db` folder. Deleting it resets the indexed vector collection.

## Roadmap

- Baseline RAG
- React frontend
- FastAPI backend
- Document management API
- Advanced retrieval experiments
- Hybrid retrieval and reranking
- Evaluation pipeline
- Agentic RAG

## License

Add a license if you intend to publish or open-source the project.

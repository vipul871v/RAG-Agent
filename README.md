# RAG Agent

A local Retrieval-Augmented Generation (RAG) agent that indexes documents and answers questions using retrieved context. It uses Ollama for embeddings and chat, LangChain for the agent workflow, semantic chunking, and ChromaDB for persistent vector search.

## Features

- Loads PDF, TXT, Markdown, DOCX, CSV, XLSX, PPTX, HTML, and JSON files
- Creates semantic document chunks
- Stores embeddings in a persistent ChromaDB collection
- Retrieves the top four relevant chunks for each question
- Streams answers from a local Ollama chat model
- Includes source filenames and page numbers when available
- Runs entirely locally, except for the Ollama service

## How It Works

1. `main.py` initializes the Ollama embedding model.
2. Files from `documents/` are loaded by format-specific loaders.
3. Semantic chunking splits the extracted text.
4. Chunk embeddings are stored in `chroma_db/`.
5. The agent searches ChromaDB for relevant context.
6. The chat model generates a streamed answer grounded in retrieved content.

```text
documents/ -> document loader -> semantic chunker -> ChromaDB
                                                      |
                                                      v
user question -> similarity search -> Ollama chat model -> answer
```

## Requirements

- Windows, Linux, or macOS
- Python 3.11 or later
- [Ollama](https://ollama.com/) running locally
- `ollama` models for chat and embeddings

## Installation

Clone the repository and enter the project directory:

```powershell
git clone https://github.com/vipul871v/RAG-Agent.git
cd RAG-Agent
```

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the Python dependencies:

```powershell
pip install langchain langchain-core langchain-ollama langchain-chroma langchain-experimental pymupdf python-docx python-pptx openpyxl beautifulsoup4
```

## Start Ollama

Install Ollama, then start the service and pull the default models:

```powershell
ollama pull embeddinggemma:latest
ollama pull qwen3.5:4b
```

You can verify Ollama is available at:

```text
http://localhost:11434
```

## Configuration

The application reads these environment variables. Its defaults are defined in the code and generally match the values below.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_EMBEDDING_MODEL` | `embeddinggemma:latest` | Model used to generate embeddings |
| `OLLAMA_CHAT_MODEL` | `qwen3.5:4b` | Model used to answer questions |
| `DOCUMENTS_PATH` | `<project>/documents` | File or directory to index |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage directory |
| `CHROMA_COLLECTION_NAME` | `rag_documents` | ChromaDB collection name |

The current `.env` file is a project configuration reference. The application reads process environment variables directly, so export the values in your shell or use your preferred environment loader before starting the app.

Example PowerShell configuration:

```powershell
$env:OLLAMA_BASE_URL="http://localhost:11434"
$env:OLLAMA_EMBEDDING_MODEL="embeddinggemma:latest"
$env:OLLAMA_CHAT_MODEL="qwen3.5:4b"
$env:DOCUMENTS_PATH="C:\path\to\your\documents"
$env:CHROMA_PERSIST_DIR="./chroma_db"
$env:CHROMA_COLLECTION_NAME="rag_documents"
```

## Run the Agent

Place documents in `documents/`, or set `DOCUMENTS_PATH` to another file or directory.

```powershell
python main.py
```

The application loads and indexes the documents, then opens an interactive prompt:

```text
You: Summarize the main experience listed in the documents.
Assistant: ...
You: quit
```

Enter `exit` or `quit` to stop the application.

## Supported Documents

| Format | Extensions |
|---|---|
| PDF | `.pdf` |
| Text | `.txt`, `.md` |
| Microsoft Word | `.docx` |
| CSV | `.csv` |
| Excel | `.xlsx` |
| PowerPoint | `.pptx` |
| HTML | `.html` |
| JSON | `.json` |

Unsupported files are skipped with a warning.

## Project Structure

```text
RAG-Agent/
|-- main.py                  # Application entry point
|-- documents/               # Source documents
|-- chroma_db/               # Persistent vector database
|-- scripts/
|   |-- agent/               # LangChain agent and retrieval tools
|   |-- config/              # Environment-backed configuration
|   |-- embeddings/          # Ollama embedding model
|   |-- generation/          # Ollama chat model and system prompt
|   |-- ingestion/           # Document loaders and semantic chunking
|   |-- retrieval/           # ChromaDB similarity retrieval
|   `-- vectorstore/         # ChromaDB persistence and IDs
`-- README.md
```

## Troubleshooting

### Ollama connection fails

Confirm that Ollama is running and that the configured base URL is reachable:

```powershell
curl http://localhost:11434/api/tags
```

### Model is not found

Pull the configured chat or embedding model:

```powershell
ollama pull embeddinggemma:latest
ollama pull qwen3.5:4b
```

### No documents are found

- Confirm files exist in `DOCUMENTS_PATH`.
- Use a supported file extension.
- Ensure at least one file contains extractable text.

### Answers do not update after adding documents

Documents are indexed each time `main.py` starts. If stale chunks remain after changing source files or chunking behavior, back up and remove `chroma_db/`, then run the application again to rebuild the collection.

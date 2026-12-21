
from argparse import ArgumentParser
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_DOCUMENT = Path(__file__).resolve().parent / "VipulV-2 page.pdf"
DB_DIRECTORY = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "resume_ollama_embeddinggemma"
OLLAMA_EMBEDDING_MODEL = "embeddinggemma"
OLLAMA_EMBEDDING_URL = "http://localhost:11434/api/embed"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


def verify_embedding_model() -> None:
    request = Request(OLLAMA_TAGS_URL, method="GET")
    with urlopen(request, timeout=10) as response:
        payload = json.load(response)

    models = payload.get("models")
    if not isinstance(models, list):
        raise ValueError("Ollama returned an invalid model list.")

    model_is_installed = any(
        isinstance(model, dict)
        and isinstance(model.get("name"), str)
        and (
            model["name"] == OLLAMA_EMBEDDING_MODEL
            or model["name"].startswith(f"{OLLAMA_EMBEDDING_MODEL}:")
        )
        for model in models
    )
    if not model_is_installed:
        raise RuntimeError(
            f"Ollama embedding model '{OLLAMA_EMBEDDING_MODEL}' is not installed. "
            f"Install it with: ollama pull {OLLAMA_EMBEDDING_MODEL}"
        )


class OllamaLocalEmbeddings(Embeddings):
    """Create embeddings through the local Ollama HTTP API."""

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        request = Request(
            OLLAMA_EMBEDDING_URL,
            data=json.dumps({
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": texts,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urlopen(request, timeout=120) as response:
            payload = json.load(response)

        vectors = payload.get("embeddings")
        if (
            not isinstance(vectors, list)
            or len(vectors) != len(texts)
            or any(
                not isinstance(vector, list)
                or any(not isinstance(value, (int, float)) for value in vector)
                for vector in vectors
            )
        ):
            raise ValueError("Ollama returned an invalid embedding response.")

        return [
            [float(value) for value in vector]
            for vector in vectors
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed([text])
        return vectors[0]


def load_documents(file_path: str | Path):
    """Load a PDF, TXT, or Markdown file and return LangChain documents."""
    path = Path(file_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Document path is not a file: {path}")

    extension = path.suffix.lower()

    source = str(path.resolve())
    if extension == ".pdf":
        with pymupdf.open(path) as pdf:
            documents = [
                Document(
                    page_content=page.get_text(),
                    metadata={"source": source, "page": page_number},
                )
                for page_number, page in enumerate(pdf)
            ]
    elif extension in {".txt", ".md"}:
        documents = [
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": source},
            )
        ]
    else:
        raise ValueError(
            f"Unsupported file type '{extension}'. Use PDF, TXT, or MD."
        )

    documents = [
        document
        for document in documents
        if document.page_content.strip()
    ]

    if not documents:
        raise ValueError("No readable text was found in the document.")

    return documents


def index_documents(file_path: str | Path):
    """Split a document, embed its chunks, and store them in Chroma."""
    verify_embedding_model()
    documents = load_documents(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("The document did not produce any text chunks.")

    embeddings = OllamaLocalEmbeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIRECTORY),
    )

    source = str(Path(file_path).expanduser().resolve())
    vector_store.delete(where={"source": source})
    vector_store.add_documents(chunks)

    return len(chunks)


def main():
    parser = ArgumentParser(
        description="Embed a PDF, TXT, or Markdown document in Chroma"
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=str(DEFAULT_DOCUMENT),
        help="Path to the document",
    )
    args = parser.parse_args()

    chunk_count = index_documents(args.file)
    print(f"Embedded {chunk_count} chunks from {args.file}")
    print(f"Vector database saved to {DB_DIRECTORY}")


if __name__ == "__main__":
    main()
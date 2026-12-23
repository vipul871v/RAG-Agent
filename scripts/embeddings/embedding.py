
import os

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings


class EmbeddingModel:

    def __init__(self):

        self.model_name = os.getenv(
            "OLLAMA_EMBEDDING_MODEL",
            "embeddinggemma:latest"
        )

        self.base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434"
        )

        self.embeddings: Embeddings = OllamaEmbeddings(
            model=self.model_name,
            base_url=self.base_url
        )

    def get_embeddings(self) -> Embeddings:
        return self.embeddings


if __name__ == "__main__":

    embedding_model = EmbeddingModel()
    embeddings = embedding_model.get_embeddings()
    vector = embeddings.embed_query(
        "Python is used for backend development"
    )

    print("Model:", embedding_model.model_name)
    print("Embedding dimensions:", len(vector))
    print("First 5 values:", vector[:5])

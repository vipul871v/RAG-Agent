
import hashlib
import json
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma


class ChromaStore:

    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: str = "./chroma_db",
        collection_name: str = "rag_documents"
    ):

        self.embeddings = embeddings
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory)
        )

    def _generate_ids(
        self,
        documents: list[Document]
    ) -> list[str]:

        ids = []

        for index, document in enumerate(documents):

            identity = {
                "source": document.metadata.get("source"),
                "page": document.metadata.get("page"),
                "slide": document.metadata.get("slide"),
                "sheet": document.metadata.get("sheet"),
                "row": document.metadata.get("row"),
                "chunk_index": document.metadata.get("chunk_index"),
                "start_index": document.metadata.get("start_index"),
                "batch_index": index
            }

            raw_id = json.dumps(identity, sort_keys=True)

            document_id = hashlib.sha256(
                raw_id.encode("utf-8")
            ).hexdigest()

            ids.append(document_id)

        return ids

    def add_documents(
        self,
        documents: list[Document]
    ) -> list[str]:

        if not documents:
            return []

        ids = self._generate_ids(documents)

        self.vector_store.add_documents(
            documents=documents,
            ids=ids
        )

        return ids

    def get_vector_store(self) -> Chroma:

        return self.vector_store

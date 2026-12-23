
from langchain_core.documents import Document
from langchain_chroma import Chroma


class DocumentRetriever:

    def __init__(
        self,
        vector_store: Chroma,
        top_k: int = 4
    ):

        self.vector_store = vector_store

        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": top_k
            }
        )

    def retrieve(self, query: str) -> list[Document]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        documents = self.retriever.invoke(query)

        return documents

    def get_retriever(self):

        return self.retriever

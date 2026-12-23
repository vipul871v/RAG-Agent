
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker


class DocumentChunker:

    def __init__(self, embeddings: Embeddings):

        self.semantic_chunker = SemanticChunker(
            embeddings=embeddings,
            buffer_size=1,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=90,
            sentence_split_regex=r"(?<=[.!?])\s+|\n+",
            add_start_index=True
        )

    def chunk_documents(
        self,
        documents: list[Document]
    ) -> list[Document]:

        if not documents:
            return []
        
        chunks = self.semantic_chunker.split_documents(documents)
        
        for index, chunk in enumerate(chunks, start=1):
            chunk.metadata["chunk_index"] = index
            
        return chunks

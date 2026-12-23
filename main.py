
import os

from scripts.ingestion.loader import DocumentLoader
from scripts.ingestion.chunking import DocumentChunker
from scripts.embeddings.embedding import EmbeddingModel

from scripts.vectorstore.chroma import ChromaStore
from scripts.retrieval.retriever import DocumentRetriever

from scripts.generation.llm import LLMModel
from scripts.agent.workflow import RagWorkflow


def main():

    # 1. Initialize embedding model
    embedding_model = EmbeddingModel()
    embeddings = embedding_model.get_embeddings()

    # 2. Load documents
    document_loader = DocumentLoader()
    documents = document_loader.document_loader()

    if not documents:
        raise ValueError("No documents found")

    print(f"Loaded documents: {len(documents)}")

    # 3. Perform semantic chunking
    chunker = DocumentChunker(embeddings)
    chunks = chunker.chunk_documents(documents)

    print(f"Generated chunks: {len(chunks)}")

    # 4. Initialize ChromaDB
    vector_store = ChromaStore(
        embeddings=embeddings,
        persist_directory=os.getenv(
            "CHROMA_PERSIST_DIR",
            "./chroma_db"
        ),
        collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME",
            "rag_documents"
        )
    )

    # 5. Store chunks and embeddings
    ids = vector_store.add_documents(chunks)

    print(f"Indexed chunks: {len(ids)}")

    # 6. Initialize retriever
    retriever = DocumentRetriever(
        vector_store=vector_store.get_vector_store(),
        top_k=4
    )

    # 7. Initialize LLM
    llm = LLMModel().get_llm()

    # 8. Create RAG agent
    rag_agent = RagWorkflow(
        llm=llm,
        retriever=retriever
    )

    # 9. Interactive question-answering
    print("\nRAG Agent is ready!")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        try:
            print("\nAssistant: ", end="", flush=True)
            for chunk in rag_agent.ask_stream(question):
                print(chunk, end="", flush=True)
            print()

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()

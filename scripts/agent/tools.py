
from langchain_core.tools import tool

from scripts.retrieval.retriever import DocumentRetriever


def create_retrieval_tools(
    retriever: DocumentRetriever
):

    @tool
    def search_knowledge_base(query: str) -> str:
        """
        Search the uploaded document knowledge base for
        information relevant to the user's question.

        Use this tool whenever the user asks about
        information contained in uploaded documents.
        """

        documents = retriever.retrieve(query)

        if not documents:
            return "No relevant documents were found."

        results = []

        for index, document in enumerate(documents, start=1):

            metadata = document.metadata

            source = metadata.get("source", "Unknown source")
            page = metadata.get("page")

            source_info = f"Source: {source}"

            if page is not None:
                source_info += f", Page: {page}"

            content = document.page_content.strip()

            results.append(
                f"Document {index}\n"
                f"{source_info}\n"
                f"Content:\n{content}"
            )

        return "\n\n".join(results)

    return [search_knowledge_base]

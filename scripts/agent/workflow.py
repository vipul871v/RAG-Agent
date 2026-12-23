
from collections.abc import Iterator

from langchain.agents import create_agent

from scripts.agent.tools import create_retrieval_tools
from scripts.generation.prompts import RAG_SYSTEM_PROMPT
from scripts.retrieval.retriever import DocumentRetriever


class RagWorkflow:

    def __init__(
        self,
        llm,
        retriever: DocumentRetriever
    ):

        self.llm = llm

        self.tools = create_retrieval_tools(
            retriever
        )

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=RAG_SYSTEM_PROMPT
        )

    def ask(self, question: str) -> str:
        return "".join(self.ask_stream(question))

    def ask_stream(self, question: str) -> Iterator[str]:

        if not question.strip():
            raise ValueError("Question cannot be empty")

        for chunk, metadata in self.agent.stream(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            },
            config={
                "recursion_limit": 10
            },
            stream_mode="messages",
        ):
            if metadata.get("langgraph_node") != "model":
                continue

            content = chunk.content

            if isinstance(content, str):
                if content:
                    yield content
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, str):
                        if block:
                            yield block
                    elif isinstance(block, dict):
                        text = block.get("text")
                        if isinstance(text, str) and text:
                            yield text

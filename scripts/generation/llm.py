
import os

from langchain_ollama import ChatOllama


class LLMModel:

    def __init__(self):

        self.model_name = os.getenv(
            "OLLAMA_CHAT_MODEL",
            "qwen3.5:4b"
        )

        self.base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434"
        )

        self.llm = ChatOllama(
            model=self.model_name,
            base_url=self.base_url,
            temperature=0
        )

    def get_llm(self) -> ChatOllama:

        return self.llm

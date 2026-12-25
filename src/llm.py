import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
load_dotenv()


class LLM:
    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.chat_model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")
        self.temperature = float(os.getenv("OLLAMA_TEMPERATURE", "0.0"))
        self.num_ctx = float(os.getenv("OLLAMA_NUM_CTX", "16384"))

    def get_llm(self):
        return ChatOllama(model=self.chat_model, base_url=self.base_url, temperature=self.temperature, num_ctx=self.num_ctx)
        
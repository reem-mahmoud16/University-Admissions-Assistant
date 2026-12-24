from langchain_ollama import OllamaEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()


class Embedding_Service:
    def __init__(self):
        self._embedding_model = None
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.embed_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

    def get_ollama_embedding(self):
        if self._embedding_model is None:
            self._embedding_model = OllamaEmbeddings(
                model= self.embed_model,
                base_url= self.base_url
            )
        return self._embedding_model

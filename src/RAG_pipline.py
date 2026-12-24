from src.loader import convert_all_data
from src.chunker import Chunker
from src.vector_store import Vector_Store_Service
from src.embedder import Embedding_Service
from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document
from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MARKDOWN_DIR = DATA_DIR / "markdown"
INDEX_DIR = BASE_DIR / "faiss_index"

_reranker = None

class RAG_pipeline:
    def __init__(self):
        self.chunker = Chunker()
        self.embedding_service = Embedding_Service()
        self.embeddings = self.embedding_service.get_ollama_embedding()
        self.vector_store_service = Vector_Store_Service(self.embeddings, INDEX_DIR)
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "512"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "100"))
        
    def full_pipeline(self):
        markdown_data = convert_all_data()
        chunks = self.chunker.recursive_chunker(markdown_data, self.chunk_size, self.chunk_overlap)
        vector_store = self.vector_store_service.save_via_FAISS(chunks, rebuild=True)
        return vector_store

    def get_reranker(self):
        global _reranker

        if _reranker is None:
            _reranker = Ranker(
                model_name="ms-marco-TinyBERT-L-2-v2",
                max_length=256,
                cache_dir=str(BASE_DIR / ".flashrank"),
            )
        return _reranker

    def retrieve_and_rerank(self, query, candidate_count=10, final_count=4):
        """Retrieve FAISS candidates, then keep the best pages with the reranker."""
        candidates = self.vector_store_service.get_vector_store().similarity_search(query, k=candidate_count)
        if not candidates: 
            return []
        
        passages = []
        for index, document in enumerate(candidates):
            passages.append(
                {
                    "id": index,
                    "text": document.page_content,
                    "meta": document.metadata,
                }
            )

        ranked_passages = self.get_reranker().rerank(RerankRequest(query=query, passages=passages))

        documents = []
        final_documents = ranked_passages[:final_count]
        for doc in final_documents:
            meta = dict(doc.get("meta",{}))
            meta["rerank_score"] = doc.get("score")
            documents.append(
                Document(
                    page_content=doc["text"],
                    metadata=meta,
                )
            )
        return documents

    def format_context(self, documents):
        """Format reranked pages for the research and review agents."""
        parts = []
        for document in documents:
            source = document.metadata.get("source_file", "document")  
            page = document.metadata.get("page_number", "N/A")
            parts.append(f"[Source: {source} | Page: {page}]\n{document.page_content}")
        return "\n\n---\n\n".join(parts)

    def get_context(self, query, candidate_count=10, final_count=4):
        documents = self.retrieve_and_rerank(query, candidate_count, final_count)
        context = self.format_context(documents)
        return context
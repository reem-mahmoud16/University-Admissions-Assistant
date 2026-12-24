from pathlib import Path
from langchain_community.vectorstores import FAISS


_vector_store = None

class Vector_Store_Service:
    def __init__(self, embeddings, index_dir):
        self.vector_store = _vector_store
        self.embeddings = embeddings
        self.index_dir = Path(index_dir)

    def save_via_FAISS(self, chunks, rebuild: bool = False):
        global _vector_store
        if not chunks:
            raise ValueError("Cannot build FAISS index from empty chunks.")
        if self.embeddings is None:
            raise ValueError("An embeddings model is required to build the FAISS index.")
        
        if _vector_store is not None and self.vector_store is not _vector_store:
            self.vector_store = _vector_store

        if self.vector_store is None or rebuild:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
            self.vector_store.save_local(str(self.index_dir))
            _vector_store = self.vector_store
        return self.vector_store

    def get_vector_store(self,  embeddings= None):
        """Load the local index, or create it from the PDFs on the first run."""
        global _vector_store

        active_embeddings = embeddings or self.embeddings
        if _vector_store is not None:
            return _vector_store

        index_file = self.index_dir / "index.faiss"
        if not index_file.exists():
            raise FileNotFoundError(
                f"FAISS index not found. Run the indexing"
                " pipeline first."
                )
        if active_embeddings is None:
            raise ValueError(
                "An embeddings model is required to load the FAISS index."
            )

        self.embeddings = active_embeddings
        _vector_store = FAISS.load_local(
            str(self.index_dir),
            active_embeddings,
            allow_dangerous_deserialization=True,
        )
        self.vector_store = _vector_store
        return _vector_store
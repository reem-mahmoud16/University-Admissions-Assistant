from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class Chunker:
    def __init__(self):
        self.embeddings = None

    def semantic_chunker(self, embeddings, docs: list[Document],  min_chunk_size: int)-> list[Document]:
        if min_chunk_size < 0:
            raise ValueError("Non reasonable size value.")
        if embeddings is None:
            raise ValueError("Empty embeddings input.")
        if not docs:
            raise ValueError("No documents found.")
        
        self.embeddings = embeddings
        semantic_splitter = SemanticChunker(
            self.embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=95,
            min_chunk_size = min_chunk_size  # Avoid tiny fragments early
        )
        semantic_chunks = semantic_splitter.split_documents(docs)
        return semantic_chunks

    def recursive_chunker(self, docs: list[Document],  chunk_size: int, chunk_overlap: int)-> list[Document]:
        if chunk_size <= 0 or chunk_overlap < 0:
            raise ValueError("Non reasonable size value.")
        if chunk_overlap >= chunk_size: 
            raise ValueError("Chunk overlap can't be greater than chunk size.")
        
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        recursive_chunks = recursive_splitter.split_documents(docs)
        return recursive_chunks

    def hybrid_chunker(self, docs: list[Document], embeddings, min_chunk_size: int, chunk_size: int, chunk_overlap: int)-> list[Document]:
        if min_chunk_size >= chunk_size: 
                raise ValueError("Minimum chunk size can't be greater than chunk size.")
        
        semantic_chunks = self.semantic_chunker(embeddings, docs,  min_chunk_size)
        final_chunks = self.recursive_chunker(semantic_chunks,  chunk_size, chunk_overlap)
        return final_chunks


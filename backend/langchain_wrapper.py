# backend/langchain_wrapper.py
from langchain.schema import Document
from langchain.vectorstores.base import VectorStoreRetriever
from backend.vectorstore import VectorStore
from typing import List

class LCVectorStoreRetriever(VectorStoreRetriever):
    """Wrap our VectorStore to be compatible with LangChain"""
    def __init__(self, vectorstore: VectorStore, top_k: int = 5):
        self.vectorstore = vectorstore
        self.top_k = top_k

    def get_relevant_documents(self, query: str) -> List[Document]:
        chunks = self.vectorstore.query(query, top_k=self.top_k)
        # Convert each chunk to a LangChain Document object
        return [Document(page_content=text, metadata={"source": fname}) for text, fname in chunks]

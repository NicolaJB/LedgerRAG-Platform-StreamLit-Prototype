# backend/vectorstore.py
import os
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import PyPDF2
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# -----------------------------
# Paths (relative to project root)
# -----------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))  # one level above backend/
DOCS_DIR = os.path.join(PROJECT_ROOT, "data", "docs")
VECTORSTORE_PATH = os.path.join(PROJECT_ROOT, "data", "faiss_index.pkl")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500  # words per chunk

class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.documents: List[str] = []  # text chunks
        self.filenames: List[str] = []  # corresponding filenames
        self.index = None
        self.embeddings: np.ndarray = None  # precomputed embeddings

    def load_documents(self):
        """Load all .txt and .pdf files from DOCS_DIR and split into chunks."""
        if not os.path.exists(DOCS_DIR):
            raise FileNotFoundError(f"Document directory not found: {DOCS_DIR}")

        for fname in os.listdir(DOCS_DIR):
            path = os.path.join(DOCS_DIR, fname)
            if os.path.isfile(path):
                if fname.endswith(".txt"):
                    with open(path, "r", encoding="utf-8") as f:
                        text = f.read()
                        self._add_chunks(text, fname)
                elif fname.endswith(".pdf"):
                    text = self._read_pdf(path)
                    if not text.strip():
                        print(f"Warning: {fname} has no extractable text")
                    self._add_chunks(text, fname)

        print(f"Loaded {len(self.documents)} chunks from {len(set(self.filenames))} files.")

    def _read_pdf(self, path: str) -> str:
        """Extract text from a PDF file."""
        text = ""
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    def _add_chunks(self, text: str, fname: str):
        """Split text into chunks and associate with filename."""
        words = text.split()
        for i in range(0, len(words), CHUNK_SIZE):
            chunk = " ".join(words[i:i + CHUNK_SIZE])
            self.documents.append(chunk)
            self.filenames.append(fname)

    def build_index(self):
        """Compute embeddings once and build FAISS index."""
        if not self.documents:
            raise ValueError("No documents loaded to build index.")

        # Precompute embeddings and store in memory
        self.embeddings = self.model.encode(self.documents, convert_to_numpy=True, show_progress_bar=True)

        # Build FAISS index for future use
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)
        print(f"FAISS index built with {self.index.ntotal} vectors.")

        # Save index, filenames, documents, and embeddings
        with open(VECTORSTORE_PATH, "wb") as f:
            pickle.dump({
                "index": self.index,
                "filenames": self.filenames,
                "documents": self.documents,
                "embeddings": self.embeddings
            }, f)
        print(f"FAISS index and embeddings saved to {VECTORSTORE_PATH}")

    def load_index(self):
        """Load FAISS index and precomputed embeddings from disk."""
        if not os.path.exists(VECTORSTORE_PATH):
            print(f"Vectorstore not found at {VECTORSTORE_PATH}. Building new index...")
            self.load_documents()
            self.build_index()
            return

        with open(VECTORSTORE_PATH, "rb") as f:
            data = pickle.load(f)
            self.index = data["index"]
            self.filenames = data["filenames"]
            self.documents = data["documents"]
            self.embeddings = data.get("embeddings", None)

        # If embeddings were not saved, compute them once
        if self.embeddings is None:
            print("Precomputing embeddings for loaded documents...")
            self.embeddings = self.model.encode(self.documents, convert_to_numpy=True, show_progress_bar=True)

        print(f"FAISS index loaded with {self.index.ntotal} vectors.")

    def query(self, query_text: str, top_k: int = 5, min_similarity: float = 0.3) -> List[Tuple[str, str]]:
        """
        Return top_k document chunks most similar to query_text using precomputed embeddings.
        Deduplicates results by filename (at most one chunk per file).
        Each result is a tuple: (chunk_text, source_filename)
        """
        if self.embeddings is None or not len(self.documents):
            raise ValueError("Documents or embeddings not loaded.")

        # Compute query embedding only
        query_embedding = self.model.encode([query_text], convert_to_numpy=True)

        # Cosine similarity
        sims = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(sims)[::-1]  # descending order

        results = []
        seen_files = set()
        for idx in top_indices:
            fname = self.filenames[idx]
            if sims[idx] >= min_similarity and fname not in seen_files:
                results.append((self.documents[idx], fname))
                seen_files.add(fname)
            if len(results) >= top_k:
                break

        return results

# -----------------------------
# For testing
# -----------------------------
if __name__ == "__main__":
    vs = VectorStore()
    vs.load_index()  # will build if missing
    query_results = vs.query("Explain risk management in banking")
    for text, fname in query_results:
        print(f"\nFile: {fname}\n{text[:300]}...\n")

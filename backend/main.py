# backend/main.py
import os
import traceback
import re
from typing import List

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from transformers import pipeline

# -------------------------------
# LangChain (modern, safe imports)
# -------------------------------
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline

from backend.vectorstore import VectorStore

# -------------------------------------------------
# FastAPI app
# -------------------------------------------------
app = FastAPI(title="LedgerRAG_FAISS API")

# -------------------------------------------------
# VectorStore init
# -------------------------------------------------
vs = VectorStore()

try:
    vs.load_index()
    print("FAISS index loaded successfully.")
except Exception as e:
    print(f"Index load failed: {e}. Rebuilding…")
    vs.load_documents()
    vs.build_index()

# -------------------------------------------------
# Request model
# -------------------------------------------------
class RAGRequest(BaseModel):
    query: str
    top_k: int = 5
    provider: str = "hf"  # hf | offline | langchain

# -------------------------------------------------
# Root
# -------------------------------------------------
@app.get("/")
def root():
    return {"status": "LedgerRAG_FAISS is running"}

# -------------------------------------------------
# Search endpoint
# -------------------------------------------------
@app.get("/search")
def search(query: str = Query(...), top_k: int = 5):
    if not vs.documents:
        raise HTTPException(status_code=404, detail="No documents loaded")

    results = vs.query(query, top_k=min(top_k, 3))

    return {
        "query": query,
        "top_k": top_k,
        "results": [
            {
                "filename": fname,
                "snippet": chunk[:400].replace("\n", " ")
            }
            for chunk, fname in results
        ]
    }

# -------------------------------------------------
# HuggingFace LLM wrapper (non-LangChain)
# -------------------------------------------------
class HFLLM:
    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_new_tokens: int = 256,
        num_beams: int = 4
    ):
        self.pipe = pipeline(
            "text2text-generation",
            model=model_name,
            max_new_tokens=max_new_tokens,
            clean_up_tokenization_spaces=True
        )
        self.num_beams = num_beams

    def generate(self, prompt: str) -> str:
        try:
            out = self.pipe(prompt, do_sample=False, num_beams=self.num_beams)
            return out[0]["generated_text"].strip()
        except Exception:
            print(traceback.format_exc())
            return "Information not available."

# -------------------------------------------------
# LangChain retriever adapter (CORRECT)
# -------------------------------------------------
class LangChainRetriever(BaseRetriever):
    def __init__(self, vectorstore: VectorStore, k: int = 3):
        self.vectorstore = vectorstore
        self.k = k

    def _get_relevant_documents(self, query: str) -> List[Document]:
        retrieved = self.vectorstore.query(query, top_k=self.k)
        return [
            Document(
                page_content=text,
                metadata={"source": fname}
            )
            for text, fname in retrieved
        ]

# -------------------------------------------------
# Citation counter
# -------------------------------------------------
def count_citations(text: str) -> int:
    return len(set(re.findall(r"\[(\d+)\]", text)))

# -------------------------------------------------
# Ask endpoint (RAG)
# -------------------------------------------------
@app.post("/ask")
def ask_rag(request: RAGRequest):
    if not vs.documents:
        raise HTTPException(status_code=404, detail="No documents loaded")

    top_k = min(request.top_k, 5)

    # -------------------------
    # OFFLINE MODE
    # -------------------------
    if request.provider == "offline":
        retrieved = vs.query(request.query, top_k=top_k)

        if not retrieved:
            return {
                "query": request.query,
                "answer": "Information not available.",
                "sources": [],
                "snippets": [],
                "confidence": "low"
            }

        context = "\n".join(
            f"[{i}] {fname}: {chunk[:450]}"
            for i, (chunk, fname) in enumerate(retrieved, 1)
        )

        return {
            "query": request.query,
            "answer": context,
            "sources": list({f for _, f in retrieved}),
            "snippets": [c[:300] + "..." for c, _ in retrieved],
            "confidence": "low"
        }

    # -------------------------
    # LANGCHAIN MODE
    # -------------------------
    if request.provider == "langchain":
        hf_pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=256
        )

        lc_llm = HuggingFacePipeline(pipeline=hf_pipe)

        retriever = LangChainRetriever(vs, k=top_k)

        qa_chain = RetrievalQA.from_chain_type(
            llm=lc_llm,
            retriever=retriever,
            return_source_documents=True
        )

        result = qa_chain.invoke({"query": request.query})

        answer = result.get("result", "").strip()
        docs = result.get("source_documents", [])

        if not answer or len(answer) < 30:
            answer = "Information not available."

        sources = [d.metadata.get("source", "unknown") for d in docs]

        return {
            "query": request.query,
            "answer": answer,
            "sources": list(set(sources)),
            "snippets": [d.page_content[:300] + "..." for d in docs],
            "confidence": "high" if len(sources) >= 2 else "low"
        }

    # -------------------------
    # HUGGINGFACE MODE
    # -------------------------
    retrieved = vs.query(request.query, top_k=top_k)

    if not retrieved:
        return {
            "query": request.query,
            "answer": "Information not available.",
            "sources": [],
            "snippets": [],
            "confidence": "low"
        }

    context = "\n".join(
        f"[{i}] {fname}: {chunk[:450]}"
        for i, (chunk, fname) in enumerate(retrieved, 1)
    )

    llm = HFLLM()

    prompt = f"""
You are a financial domain assistant.

Answer using ONLY the context below.
Cite sources using [number].

Context:
{context}

Question:
{request.query}

Answer:
"""

    answer = llm.generate(prompt)

    if not answer or len(answer) < 30:
        answer = "Information not available."

    confidence = "high" if count_citations(answer) >= 2 else "low"

    return {
        "query": request.query,
        "answer": answer,
        "confidence": confidence,
        "sources": list({f for _, f in retrieved}),
        "snippets": [c[:300] + "..." for c, _ in retrieved]
    }

# -------------------------------------------------
# Files endpoint
# -------------------------------------------------
@app.get("/files")
def list_files():
    files = []
    try:
        files = [f for f in os.listdir("documents") if f.endswith(".pdf")]
    except FileNotFoundError:
        print("Documents directory not found.")
    return {"files": [{"filename": f, "num_chunks": 0} for f in files]}

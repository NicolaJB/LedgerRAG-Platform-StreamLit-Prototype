# offline_test.py
from backend.vectorstore import VectorStore

vs = VectorStore()
vs.load_index()  # will build if missing

query = "ledger reconciliation"
top_k = 3
results = vs.query(query, top_k=top_k)

print(f"\n=== SEARCH RESULTS ===\nQuery: {query}\nTop K: {top_k}\n")
for i, (chunk, fname) in enumerate(results, 1):
    print(f"[{i}] File: {fname}\nSnippet: {chunk[:300]}...\n")

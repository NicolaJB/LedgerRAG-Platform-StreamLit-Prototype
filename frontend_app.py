# frontend_app.py
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"  # FastAPI backend

st.set_page_config(page_title="LedgerRAG_FAISS", page_icon="📄")

st.title("Ledger RAG Document Assistant 📝")

st.markdown(
    """
    This interface queries the LedgerRAG_FAISS backend.
    - Select a provider: `hf` (HuggingFace), `langchain`, or `offline`.
    - Enter your question below.
    """
)

# Sidebar
provider = st.sidebar.selectbox("Choose provider", ["hf", "langchain", "offline"])
top_k = st.sidebar.slider("Top K documents", 1, 10, 5)

# User input
query = st.text_input("Enter your query:")

if st.button("Ask"):
    if not query:
        st.warning("Please enter a query.")
    else:
        try:
            response = requests.post(
                f"{API_URL}/ask",
                json={"query": query, "provider": provider, "top_k": top_k},
                timeout=30
            ).json()

            st.subheader("Answer")
            st.write(response.get("answer", "No answer returned"))

            st.subheader("Sources")
            for src in response.get("sources", []):
                st.write(f"- {src}")

            st.subheader("Snippets")
            for snip in response.get("snippets", []):
                st.code(snip)

            st.info(f"Confidence: {response.get('confidence', 'unknown')}")

        except Exception as e:
            st.error(f"Error querying backend: {e}")

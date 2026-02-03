# streamlit_app.py
import streamlit as st
import requests

# --- Page config ---
st.set_page_config(page_title="LedgerRAG Platform", layout="wide")

# --- Title & description ---
st.title("LedgerRAG Platform")
st.subheader("Enterprise Retrieval-Augmented AI for Financial & Trading Systems")

st.markdown("""
This interface demonstrates **Retrieval-Augmented Generation (RAG)** over pre-loaded financial documents.  
- Query your documents for grounded answers.  
- Select **Offline** or **LLM-powered** mode.  
- Sources revealed with your results.
""")

# --- Mode selection ---
mode = st.radio("Select Mode:", ["Offline", "LLM"], help="Choose between offline retrieval or using a powerful LLM to get answers.")

# --- Chunk size selection ---
chunk_size = st.selectbox(
    "Select chunk size (high chunk size means a heavier search):",
    ["Low", "Medium", "High"],
    help="Choose the number of document chunks to be processed. Higher chunk sizes may take longer to process."
)

# --- Query input ---
query = st.text_input("Enter your financial query:", placeholder='Example: "What were the total expenses in Q4 2025?"')

# --- Submit button ---
if st.button("Get Answer"):
    if not query:
        st.warning("Please enter a query.")
    else:
        # Prepare payload for API call
        payload = {
            "query": query,
            "top_k": 5,  # Example: Change based on user input if required
            "provider": mode.lower()  # 'offline' or 'llm'
        }

        try:
            # Make a request to your FastAPI backend (assumes the backend is running on localhost at port 8000)
            url = "http://localhost:8000/ask"
            response = requests.post(url, json=payload)

            if response.status_code == 200:
                result = response.json()

                # --- Display results ---
                st.markdown("### Answer")
                st.write(result["answer"])

                st.markdown(f"**Confidence Level:** {result['confidence']}")
                st.markdown("### Sources & Snippets")
                for i, source in enumerate(result["sources"]):
                    st.markdown(f"**[{i+1}] {source}**")
                    st.text_area(f"Snippet {i+1}", result["snippets"][i], height=100)

                # Communicate processing time based on chunk size
                if chunk_size == "High":
                    st.info("Processing with High chunk size may take longer.")
                elif chunk_size == "Low":
                    st.info("Processing with Low chunk size is faster but less context may be captured.")
                elif chunk_size == "Medium":
                    st.info("Processing with Medium chunk size.")
            else:
                st.error("Error fetching data from backend. Please try again.")

        except requests.exceptions.RequestException as e:
            st.error(f"Error: {e}")

# --- Footer ---
st.markdown("---")
st.caption("LedgerRAG Platform – Powered by Offline and LLM retrieval workflows")

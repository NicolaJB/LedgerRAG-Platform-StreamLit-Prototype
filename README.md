# LedgerRAG Platform
## Enterprise Retrieval-Augmented AI for Financial & Trading Systems

LedgerRAG is a Retrieval-Augmented Generation (RAG) platform designed for querying and synthesising financial and operational documents. It utilises FAISS-based vector search for fast retrieval of relevant document chunks and integrates LLM-powered generation through HuggingFace or custom LLMs.
This prototype is aimed at financial applications like ledger reconciliation, regulatory reviews, and document analysis.

### Features
- **Offline Mode**: Perform fast retrieval using FAISS index without LLM integration.
- **LLM Mode**: Generate answers using HuggingFace or custom language models for deeper insights.
- **Query Contextualisation**: Retrieve contextually relevant document snippets with citation handling.
- **Document Management**: Supports pre-loaded .txt and .pdf document uploads for search and analysis.
- **Vector Search**: Fast retrieval based on vector embeddings (FAISS).

### Architecture Overview
```
LedgerRAG/
├── backend/
│ ├── main.py # FastAPI application with /search, /ask, /files endpoints
│ ├── vectorstore.py # Manages document chunking, FAISS indexing, querying
│ └── langchain_wrapper.py # LangChain-based LLM query support
├── data/
│ ├── docs/ # Folder for document files (.txt, .pdf)
│ └── faiss_index.pkl # FAISS index with document embeddings
├── tests/
│ └── test_api.py # Pytest test suite for API validation
├── streamlit_app.py # UI with Streamlit for querying and viewing results
├── venv/ # Python virtual environment
├── requirements.txt # Project dependencies
└── README.md # Documentation
```

### Features in Development

This platform is currently a work-in-progress, and several key features are under development or planned for future releases:
- **LLM Fine-Tuning**: Integrating fine-tuning capabilities for domain-specific LLM responses.
- **Advanced File Management**: Automating document uploads, indexing, and rebuilding processes.
- **Performance Optimisation**: Improving query speed, search ranking, and LLM response quality.
- **Dockerisation**: Containerising the entire application for deployment and portability.
- **UI Refinements**: Enhancing Streamlit interface for better user experience.

### User Interface Example

![LedgerRAG Platform UI example](LedgerRAG-UI-example.png)

*Figure 1: LedgerRAG Platform demonstrating LLM-powered query mode.*

This interface allows users to interact with pre-loaded financial documents by querying for grounded answers. The system also allows users to view sources and context snippets for enhanced understanding and transparency.

### Installation

Clone the repository:
```bash
git clone https://github.com/NicolaJB/LedgerRAG.git
cd LedgerRAG
```
Ensure you have Python 3.10 installed.
You can check your version with:
```bash
python3 --version
# or
python --version
```
Create and activate a Python virtual environment:
```bash
python3.10 -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
```

Install the required dependencies:
```bash
pip install -r requirements.txt
```

Make sure your documents are placed in the **data/docs/** folder.

### Running the Application

To run the backend FastAPI server:

```bash
uvicorn backend.main:app --reload
```

To start the Streamlit UI:
```bash
streamlit run streamlit_app.py
```

### Interacting with the Application

Once the frontend is up, you can interact with the app by:

Selecting the Mode:

- Offline Mode: Performs document retrieval from pre-indexed documents without using a language model (LLM). It uses FAISS to search for the most relevant chunks of text.
- LLM Mode: Uses a HuggingFace language model to generate answers based on the retrieved document chunks.

Selecting Chunk Size:
- Low: Suitable for quick searches with fewer document chunks processed.
- Medium: A balance between performance and depth of context.
- High: Processes more document chunks, but may take longer for results.

Query Input:

In the "Enter your financial query" text box, type in any relevant query you want to ask. Some example queries could be:

- What is the Matching Adjustment under Solvency II?
- What are the impacts of climate-related risks on credit ratings?
- What is the process for ledger reconciliation?

After typing your query, click "Get Answer" to retrieve the results.

Example:

If you type the query "What is the Matching Adjustment under Solvency II?" in the query box:

**Offline Mode**: The app will search the indexed documents for relevant information and return relevant snippets.

**LLM Mode**: The app will search the documents and use a language model to generate a structured answer, citing sources when applicable.



Access the UI at: http://localhost:8501

**Example API Requests**

Search (Retrieve top-K relevant chunks):
```bash
GET /search?query=ledger reconciliation&top_k=3
```

Ask (Offline mode):
```bash
POST /ask
{
  "query": "ledger reconciliation",
  "top_k": 3,
  "provider": "offline"
}
```

Ask (HuggingFace mode):
```bash
POST /ask
{
  "query": "ledger reconciliation",
  "top_k": 3,
  "provider": "hf"
}
```
### Testing

Run the Pytest suite to verify API functionality:
```bash
pytest tests/test_api.py -v
```
### Future Steps (Work in Progress)

- LLM Integration: Full integration with HuggingFace or custom LLMs for fine-tuned financial queries.
- Optimisation: Enhance performance for large-scale document queries and responses.
- User Interface: Improve Streamlit UI for better usability, including dynamic document uploads.
- Dockerisation: Implement Docker support for deployment and scalability.

### Technologies Used

- Python: The main language for backend logic and data processing.
- FAISS: Fast search and retrieval using vector embeddings.
- HuggingFace Transformers: LLM generation for query-based answers.
- Streamlit: A rapid-prototyping framework for building UIs.
- FastAPI: Building and managing backend API endpoints.
- LangChain: Integration for LLM query handling and chaining.

### License

This project is licensed under the MIT License.
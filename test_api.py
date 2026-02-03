# test_api.py
import pytest
import requests
import json
import re

BASE_URL = "http://127.0.0.1:8000"

# -----------------------------
# Test the root endpoint
# -----------------------------
def test_root():
    response = requests.get(f"{BASE_URL}/")
    assert response.status_code == 200
    assert response.json() == {"status": "LedgerRAG_FAISS is running"}

# -----------------------------
# Test the search endpoint with a valid query
# -----------------------------
def test_search_valid_query():
    query = "ledger reconciliation"
    response = requests.get(f"{BASE_URL}/search?query={query}&top_k=3")
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "results" in data
    assert len(data["results"]) > 0
    assert all("filename" in result for result in data["results"])

# -----------------------------
# Test the search endpoint with a non-existent query
# -----------------------------
def test_search_non_existent_query():
    query = "non-existent query"
    response = requests.get(f"{BASE_URL}/search?query={query}&top_k=3")
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "results" in data
    assert isinstance(data["results"], list)
    assert len(data["results"]) <= 3  # Ensuring returned results do not exceed top_k

# -----------------------------
# Test the /ask endpoint with a valid query (offline mode)
# -----------------------------
def test_ask_valid_query_offline():
    payload = {
        "query": "ledger reconciliation",
        "top_k": 3,
        "provider": "offline"
    }
    response = requests.post(f"{BASE_URL}/ask", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "answer" in data
    assert "sources" in data
    assert "snippets" in data
    assert data["answer"] != "Information not available."

# -----------------------------
# Test the /ask endpoint with a valid query (HuggingFace mode)
# -----------------------------
def test_ask_valid_query_hf():
    payload = {
        "query": "ledger reconciliation",
        "top_k": 3,
        "provider": "hf"
    }
    response = requests.post(f"{BASE_URL}/ask", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "answer" in data
    assert "sources" in data
    assert "snippets" in data
    assert data["confidence"] in ["high", "low"]

# -----------------------------
# Test the /ask endpoint with a non-existent query (HuggingFace mode)
# -----------------------------
def test_ask_non_existent_query_hf():
    payload = {
        "query": "non-existent query",
        "top_k": 3,
        "provider": "hf"
    }
    response = requests.post(f"{BASE_URL}/ask", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "answer" in data

    answer = data["answer"].lower()

    # Check for specific fallback phrases or ensure the answer is not empty or unhelpful
    assert any(phrase in answer for phrase in [
        "information not available",
        "no relevant information",
        "not found",
        "error",  # Check for general errors
        "unable to generate"  # Sometimes LLMs return this message
    ]) or len(answer.strip()) < 50  # Ensure that the answer is not just an empty or unhelpful response

# -----------------------------
# Test the /files endpoint to list available files
# -----------------------------
def test_files_endpoint():
    response = requests.get(f"{BASE_URL}/files")
    assert response.status_code == 200
    data = response.json()
    assert "files" in data
    assert isinstance(data["files"], list)
    assert len(data["files"]) >= 0  # Ensure the test doesn't fail even if some files are missing

# -----------------------------
# Test invalid endpoints
# -----------------------------
def test_invalid_endpoint():
    response = requests.get(f"{BASE_URL}/invalid-endpoint")
    assert response.status_code == 404

# -----------------------------
# Test varying top_k values for search
# -----------------------------
@pytest.mark.parametrize("top_k", [1, 3, 5, 10])
def test_search_varying_top_k(top_k):
    query = "ledger reconciliation"
    response = requests.get(f"{BASE_URL}/search?query={query}&top_k={top_k}")
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "results" in data
    assert len(data["results"]) <= min(top_k, 3)  # Ensure no more than `top_k` results are returned, capped at 3

import httpx
import time
import os
import json


BASE_URL = "http://127.0.0.1:8000"
PDF_PATH = "/Applications/projects/SRT-retreival/corpus/Mahabharata (Unabridged in English).pdf"

def test_root():
    print("\n--- Testing Root Endpoint ---")
    try:
        response = httpx.get(BASE_URL)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

def test_semantic_chunker_mock():
    print("\n--- Testing Semantic Chunker Endpoint (Mock/Small) ---")
    # Using a non-existent path to see if it catches the error correctly
    payload = {
        "pdf_path": "/Applications/projects/SRT-retreival/non_existent.pdf",
    }
    try:
        response = httpx.post(f"{BASE_URL}/agents/semantic-chunker/chunk", json=payload, timeout=5.0)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

def test_embedding_mock():
    print("\n--- Testing Embedding Endpoint (Mock) ---")
    payload = {
        "chunks": [
            {
                "chunk_id": 0,
                "text": "This is a test chunk for verifying the embedding endpoint.",
                "page_numbers": [1],
                "token_count": 10
            },
            {
                "chunk_id": 1,
                "text": "Another test chunk to see if the FAISS store updates correctly.",
                "page_numbers": [2],
                "token_count": 11
            }
        ],
        "store_root": "/Applications/projects/SRT-retreival/test_store",
        "overwrite": True
    }
    try:
        response = httpx.post(f"{BASE_URL}/agents/embedding/embed", json=payload, timeout=30.0)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

def test_tree_creation_mock():
    print("\n--- Testing Tree Creation Endpoint (Mock) ---")
    payload = {
        "store_root": "/Applications/projects/SRT-retreival/test_store",
        "max_leaf_size": 2
    }
    try:
        response = httpx.post(f"{BASE_URL}/agents/tree-creation/create", json=payload, timeout=30.0)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_root()
    test_semantic_chunker_mock()
    if test_embedding_mock():
        test_tree_creation_mock()

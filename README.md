# SRT Retrieval API - Prototype Phase 1

This project implements a semantic retrieval pipeline for PDF documents. It features semantic chunking, embedding generation with FAISS storage, and hierarchical agglomerative tree creation for efficient topic-based retrieval.

## Project Structure

### Core Components (`agents/`)
- **[semantic_chunker.py](file:///Applications/projects/SRT-retreival/agents/semantic_chunker.py)**: Extracts text from PDFs using PyMuPDF and splits it into semantically coherent segments using sentence embeddings and cosine-similarity breakpoint detection.
- **[embedding.py](file:///Applications/projects/SRT-retreival/agents/embedding.py)**: Generates embeddings for chunks and persists them in a local FAISS store (`/faiss_store`).
- **[tree_creation.py](file:///Applications/projects/SRT-retreival/agents/tree_creation.py)**: Builds a recursive Agglomerative Clustering tree from the embeddings, enabling hierarchical navigation of the document's content.

### API Layer (`controllers/` & `main.py`)
- **[main.py](file:///Applications/projects/SRT-retreival/main.py)**: The entry point for the FastAPI application. Exposes the `/pipeline/process` endpoint to run the full pipeline.
- **[controllers/](file:///Applications/projects/SRT-retreival/controllers/)**: Contains modular API routers:
    - `semantic_chunker_endpoint.py`: Individual endpoint for chunking.
    - `embedding_endpoint.py`: Individual endpoint for embedding and FAISS indexing.
    - `tree_creation_endpoint.py`: Individual endpoint for tree construction.

### Utilities (`utils/graphs/`)
- **[generate_cluster_projection.py](file:///Applications/projects/SRT-retreival/utils/graphs/generate_cluster_projection.py)**: Visualizes chunks in 2D space using dimensionality reduction.
- **[generate_hierarchical_graph.py](file:///Applications/projects/SRT-retreival/utils/graphs/generate_hierarchical_graph.py)**: Creates a graph representation of the hierarchical tree.

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the API
```bash
python main.py
```
The server will start at `http://localhost:8000`. Access `/docs` for the interactive Swagger documentation.

### 3. Usage
You can use **[test_api.py](file:///Applications/projects/SRT-retreival/test_api.py)** as a reference for interacting with the API. The main pipeline endpoint takes a PDF path and returns the status of processing along with paths to the generated FAISS store and tree JSON.

---
> [!NOTE]
> This is Part 1 of the project (Prototype). Phase 2 will focus on RAG (Retrieval-Augmented Generation) implementation.

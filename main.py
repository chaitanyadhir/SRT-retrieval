import logging
import os
import sys
import time
from typing import List, Optional

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel

# Ensure the agents directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), "agents"))

from agents.embedding import EmbedChunks
from agents.node_connection import NodeConnectionBuilder
from agents.semantic_chunker import Chunker
from agents.tree_creation import TreeCreation
from controllers import (
    embedding_endpoint,
    node_connection_endpoint,
    semantic_chunker_endpoint,
    tree_creation_endpoint,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("SRT_API")

app = FastAPI(
    title="SRT Retrieval API",
    description="API for semantic chunking, embedding, and tree-based retrieval processing.",
    version="1.0.0",
)

# Include agent routers
app.include_router(semantic_chunker_endpoint.router)
app.include_router(embedding_endpoint.router)
app.include_router(tree_creation_endpoint.router)
app.include_router(node_connection_endpoint.router)


class PipelineRequest(BaseModel):
    pdf_path: str
    model_name: str = "all-MiniLM-L6-v2"
    breakpoint_percentile: float = 75.0
    min_chunk_sentences: int = 2
    max_chunk_sentences: int = 50
    store_root: str = os.path.dirname(os.path.abspath(__file__))
    batch_size: int = 64
    overwrite_embedding: bool = True
    distance_threshold: float = 0.5
    merge_similarity_threshold: float = 0.95
    max_leaf_size: int = 10


@app.get("/")
async def root():
    return {
        "message": "Welcome to the SRT Retrieval API. Access /docs for the Swagger UI."
    }


@app.post("/pipeline/process")
async def process_pipeline(request: PipelineRequest):
    """
    Executes the full SRT pipeline:
    1. Semantic Chunking
    2. Embedding & FAISS Storage
    3. Agglomerative Tree Creation
    4. Node Connection Graph Building
    """
    logger.info(f"Starting full pipeline processing for: {request.pdf_path}")
    start_time = time.time()

    if not os.path.exists(request.pdf_path):
        raise HTTPException(
            status_code=404, detail=f"PDF file not found at: {request.pdf_path}"
        )

    try:
        # Step 1: Semantic Chunking
        logger.info("Stage 1: Semantic Chunking")
        chunker = Chunker(
            model_name=request.model_name,
            breakpoint_percentile=request.breakpoint_percentile,
            min_chunk_sentences=request.min_chunk_sentences,
            max_chunk_sentences=request.max_chunk_sentences,
        )
        chunks = chunker.chunk_the_pdf(request.pdf_path)
        chunking_time = time.time() - start_time

        # Step 2: Embedding & Storage
        logger.info("Stage 2: Embedding & Storage")
        embed_start = time.time()
        embedder = EmbedChunks(
            model_name=request.model_name,
            store_root=request.store_root,
            batch_size=request.batch_size,
        )
        embedder.embed_chunks(chunks, overwrite=request.overwrite_embedding)
        embedding_time = time.time() - embed_start

        # Step 3: Tree Creation
        logger.info("Stage 3: Tree Creation")
        tree_start = time.time()
        tree_creator = TreeCreation(
            store_root=request.store_root,
            distance_threshold=request.distance_threshold,
            merge_similarity_threshold=request.merge_similarity_threshold,
            max_leaf_size=request.max_leaf_size,
        )
        tree = tree_creator.create_tree()
        tree_time = time.time() - tree_start

        # Step 4: Node Connections
        logger.info("Stage 4: Node Connections")
        connection_start = time.time()
        node_builder = NodeConnectionBuilder(store_root=request.store_root)
        connections = node_builder.build_connections()
        connection_time = time.time() - connection_start

        total_time = time.time() - start_time

        return {
            "status": "success",
            "message": "Pipeline processing completed successfully",
            "metrics": {
                "total_chunks": len(chunks),
                "chunking_duration_sec": round(chunking_time, 2),
                "embedding_duration_sec": round(embedding_time, 2),
                "tree_creation_duration_sec": round(tree_time, 2),
                "node_connection_duration_sec": round(connection_time, 2),
                "total_duration_sec": round(total_time, 2),
            },
            "output_paths": {
                "faiss_store": embedder.store_path,
                "tree": tree_creator._tree_path,
                "node_connections": node_builder._connections_path,
            },
        }

    except Exception as e:
        logger.exception("Pipeline processing failed")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

import os
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import sys

# Ensure the agents directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'agents'))

from semantic_chunker import Chunk
from embedding import EmbedChunks

router = APIRouter(prefix="/agents/embedding", tags=["agents"])

class ChunkItem(BaseModel):
    chunk_id: int
    text: str
    page_numbers: List[int]
    token_count: int

class EmbeddingRequest(BaseModel):
    chunks: List[ChunkItem]
    model_name: str = "all-MiniLM-L6-v2"
    store_root: str = "/"
    batch_size: int = 64
    overwrite: bool = False

@router.post("/embed")
async def embed_chunks(request: EmbeddingRequest):
    """
    Embeds chunks and stores them in a FAISS index.
    """
    try:
        # Convert Pydantic ChunkItems back to Chunk dataclasses
        chunks = [
            Chunk(
                chunk_id=c.chunk_id,
                text=c.text,
                page_numbers=c.page_numbers,
                token_count=c.token_count
            ) for c in request.chunks
        ]
        
        embedder = EmbedChunks(
            model_name=request.model_name,
            store_root=request.store_root,
            batch_size=request.batch_size
        )
        
        new_embeddings = embedder.embed_chunks(chunks, overwrite=request.overwrite)
        
        return {
            "status": "success",
            "message": f"Successfully embedded {len(chunks)} chunks.",
            "embedding_dimension": int(new_embeddings.shape[1]) if new_embeddings.size > 0 else 0,
            "store_path": embedder.store_path
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import sys

# Ensure the agents directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'agents'))

from semantic_chunker import Chunker, Chunk

router = APIRouter(prefix="/agents/semantic-chunker", tags=["agents"])

class SemanticChunkerRequest(BaseModel):
    pdf_path: str
    model_name: str = "all-MiniLM-L6-v2"
    breakpoint_percentile: float = 75.0
    min_chunk_sentences: int = 2
    max_chunk_sentences: int = 50

class ChunkResponse(BaseModel):
    chunk_id: int
    text: str
    page_numbers: List[int]
    token_count: int

@router.post("/chunk", response_model=List[ChunkResponse])
async def chunk_pdf(request: SemanticChunkerRequest):
    """
    Performs semantic chunking on a PDF file.
    """
    if not os.path.exists(request.pdf_path):
        raise HTTPException(status_code=404, detail=f"PDF file not found at: {request.pdf_path}")
    
    try:
        chunker = Chunker(
            model_name=request.model_name,
            breakpoint_percentile=request.breakpoint_percentile,
            min_chunk_sentences=request.min_chunk_sentences,
            max_chunk_sentences=request.max_chunk_sentences
        )
        chunks = chunker.chunk_the_pdf(request.pdf_path)
        
        return [
            ChunkResponse(
                chunk_id=c.chunk_id,
                text=c.text,
                page_numbers=c.page_numbers,
                token_count=c.token_count
            ) for c in chunks
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import os
import sys
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

# Ensure the agents directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from pipeline.query_process_pipeline import QueryProcessPipeline

router = APIRouter(prefix="/agents/query-retrieval", tags=["agents"])


class QueryRetrievalRequest(BaseModel):
    query: str
    top_shortlisting_k: int = 3
    top_k: int = 5
    model_name: str = "all-MiniLM-L6-v2"
    store_root: str = "/"


@router.post("/retrieve")
async def retrieve_chunks(request: QueryRetrievalRequest) -> Dict[str, Any]:
    """
    Hierarchical query retrieval endpoint.

    Payload:
      - query: natural language query string
      - top_shortlisting_k: number of children to keep at each tree level
      - top_k: final number of chunks to return
    """
    try:
        pipeline = QueryProcessPipeline(
            model_name=request.model_name,
            store_root=request.store_root,
        )
        result = pipeline.run(
            query=request.query,
            top_shortlisting_k=request.top_shortlisting_k,
            top_k=request.top_k,
        )

        # First logs: explicitly expose shortlisted leaf count
        diagnostics = result.get("diagnostics", {})
        shortlisted = diagnostics.get("shortlisted_leaf_count", 0)
        returned = diagnostics.get("returned_chunk_count", 0)
        print(
            f"[QueryRetrievalEndpoint] Shortlisted leaf nodes: {shortlisted} | "
            f"Final returned chunks (top_k): {returned}"
        )

        return {
            "status": "success",
            "message": "Query retrieval completed.",
            "diagnostics": diagnostics,
            "chunks": result.get("chunks", []),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

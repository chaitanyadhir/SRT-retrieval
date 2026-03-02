import os
import sys

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

# Ensure the agents directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "agents"))

from node_connection import NodeConnectionBuilder

router = APIRouter(prefix="/agents/node-connection", tags=["agents"])


class NodeConnectionRequest(BaseModel):
    store_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@router.post("/build")
async def build_node_connections(request: NodeConnectionRequest):
    """
    Builds the node connection graph (chunk-to-chunk edges based on shared
    entities and tree hierarchy) from the existing tree and metadata.
    """
    try:
        builder = NodeConnectionBuilder(store_root=request.store_root)
        result = builder.build_connections()

        return {
            "status": "success",
            "message": "Node connections built successfully.",
            "summary": result.get("summary", {}),
            "connections_path": os.path.join(
                request.store_root, "faiss_store", "node_connections.json"
            ),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

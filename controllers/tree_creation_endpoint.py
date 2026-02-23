import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, Optional
import sys

# Ensure the agents directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'agents'))

from tree_creation import TreeCreation

router = APIRouter(prefix="/agents/tree-creation", tags=["agents"])

class TreeCreationRequest(BaseModel):
    store_root: str = "/"
    distance_threshold: float = 0.5
    merge_similarity_threshold: float = 0.95
    max_leaf_size: int = 10
    min_leaf_size: int = 1

@router.post("/create")
async def create_tree(request: TreeCreationRequest):
    """
    Builds a recursive agglomerative tree from chunk embeddings in the FAISS store.
    """
    try:
        tree_builder = TreeCreation(
            store_root=request.store_root,
            distance_threshold=request.distance_threshold,
            merge_similarity_threshold=request.merge_similarity_threshold,
            max_leaf_size=request.max_leaf_size,
            min_leaf_size=request.min_leaf_size
        )
        
        tree = tree_builder.create_tree()
        
        return {
            "status": "success",
            "message": "Tree created successfully.",
            "tree_summary": {
                "total_leaves": len(tree_builder._collect_leaves([tree])),
                "max_depth": tree_builder._max_depth(tree),
                "top_level_branches": len(tree.get("children", []))
            },
            "tree_path": tree_builder._tree_path
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

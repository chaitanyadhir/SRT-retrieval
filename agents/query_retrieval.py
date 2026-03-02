"""
query_retrieval.py
------------------

Tree-aware query retrieval over the hierarchical structure produced by
`tree_creation.TreeCreation`.

High-level algorithm
--------------------
1. Load the stored tree.json and metadata.json produced by the pipeline.
2. Embed the incoming natural-language query with the same model used for
   chunk/leaf embeddings.
3. Starting from the root of the tree:
      - Compute cosine similarity between the query vector and every
        child's centroid/leaf embedding.
      - Keep only the top `top_shortlisting_k` children.
      - Recurse into those children and repeat until we reach leaves.
4. Collect all visited leaf nodes, log how many leaves are considered.
5. Perform a final semantic ranking step over just those shortlisted
   leaves to pick the top `top_k` chunks to return.

This class is intentionally OOP-style, mirroring the rest of the repo.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("QueryRetrieval")


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class RetrievedChunk:
    """Simple container for the final ranked chunks."""

    score: float
    chunk_id: int
    faiss_id: int
    text: str
    page_numbers: List[int]
    token_count: int


class QueryRetrieval:
    """
    Performs hierarchical query-time retrieval over the precomputed tree.

    Parameters
    ----------
    model_name : str
        Sentence-transformer model used for query embedding. Should match
        the model used for the leaf embeddings.
    store_root : str
        Root directory under which the ``faiss_store/`` folder is created.
    """

    STORE_DIR_NAME = "faiss_store"
    TREE_FILE = "tree.json"
    META_FILE = "metadata.json"

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        store_root: str = "/",
    ):
        self.model = SentenceTransformer(model_name)
        self.store_path = os.path.join(store_root, self.STORE_DIR_NAME)
        self._tree_path = os.path.join(self.store_path, self.TREE_FILE)
        self._meta_path = os.path.join(self.store_path, self.META_FILE)

        if not os.path.exists(self._tree_path):
            raise FileNotFoundError(
                f"Tree file not found at {self._tree_path}. "
                "Run TreeCreation.create_tree() first."
            )
        if not os.path.exists(self._meta_path):
            raise FileNotFoundError(
                f"Metadata file not found at {self._meta_path}. "
                "Run EmbedChunks.embed_chunks() and TreeCreation.create_tree() first."
            )

        with open(self._tree_path, "r", encoding="utf-8") as f:
            self.tree = json.load(f)
        with open(self._meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        # Build a quick lookup from faiss_id to metadata record.
        self._meta_by_faiss: Dict[int, Dict[str, Any]] = {
            int(rec["faiss_id"]): rec for rec in self.metadata
        }

        logger.info(
            "QueryRetrieval initialised – tree at %s, total metadata records: %d",
            self._tree_path,
            len(self.metadata),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_shortlisting_k: int = 3,
        top_k: int = 5,
    ) -> Tuple[List[RetrievedChunk], Dict[str, Any]]:
        """
        Perform hierarchical retrieval for a single query.

        Returns both the final ranked chunks and a small diagnostics dict that
        can be surfaced to the caller or logging.
        """
        if top_shortlisting_k <= 0:
            raise ValueError("top_shortlisting_k must be >= 1")
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")

        logger.info(
            "Starting query retrieval – query='%s', top_shortlisting_k=%d, top_k=%d",
            query,
            top_shortlisting_k,
            top_k,
        )

        # 1. Embed the query
        q_vec = self._embed_query(query)

        # 2. Walk the tree to shortlist leaf nodes
        shortlisted_leaves: List[Dict[str, Any]] = []
        self._walk_tree(
            node=self.tree,
            query_vec=q_vec,
            top_shortlisting_k=top_shortlisting_k,
            shortlisted_leaves=shortlisted_leaves,
        )

        logger.info(
            "Hierarchical shortlisting completed. Total shortlisted leaf nodes: %d",
            len(shortlisted_leaves),
        )

        # 3. Final semantic re-ranking on shortlisted leaves
        ranked_chunks = self._rank_shortlisted_leaves(
            query_vec=q_vec,
            leaves=shortlisted_leaves,
            top_k=top_k,
        )

        diagnostics = {
            "shortlisted_leaf_count": len(shortlisted_leaves),
            "returned_chunk_count": len(ranked_chunks),
            "top_shortlisting_k": top_shortlisting_k,
            "top_k": top_k,
        }

        logger.info(
            "Final ranking done. Returning %d chunks (requested top_k=%d).",
            len(ranked_chunks),
            top_k,
        )

        return ranked_chunks, diagnostics

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed the natural-language query to a float32 vector."""
        vec = self.model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )[0].astype(np.float32)
        return vec

    def _walk_tree(
        self,
        node: Dict[str, Any],
        query_vec: np.ndarray,
        top_shortlisting_k: int,
        shortlisted_leaves: List[Dict[str, Any]],
    ) -> None:
        """
        Recursively traverse the tree, at each level picking only the
        top `top_shortlisting_k` children by similarity to the query.
        """
        node_type = node.get("type", "internal")

        if node_type == "leaf":
            shortlisted_leaves.append(node)
            return

        children = node.get("children", [])
        if not children:
            return

        # Compute similarity of the query to each child.
        scores: List[Tuple[float, Dict[str, Any]]] = []
        for child in children:
            if child.get("type") == "leaf":
                vec = np.array(child["leaf_embedding"], dtype=np.float32)
            else:
                vec = np.array(child["centroid_embedding"], dtype=np.float32)
            score = _cosine_sim(query_vec, vec)
            scores.append((score, child))

        # Sort children by similarity descending and pick the top few.
        scores.sort(key=lambda x: x[0], reverse=True)
        selected = scores[: min(top_shortlisting_k, len(scores))]

        logger.debug(
            "Node %s (level=%s): shortlisted %d / %d children",
            node.get("node_id", "?"),
            node.get("level", "?"),
            len(selected),
            len(scores),
        )

        for _, child in selected:
            self._walk_tree(
                node=child,
                query_vec=query_vec,
                top_shortlisting_k=top_shortlisting_k,
                shortlisted_leaves=shortlisted_leaves,
            )

    def _rank_shortlisted_leaves(
        self,
        query_vec: np.ndarray,
        leaves: List[Dict[str, Any]],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """
        Compute cosine similarity between the query and each shortlisted
        leaf, then return the top_k as RetrievedChunk objects.
        """
        if not leaves:
            return []

        scored: List[RetrievedChunk] = []
        for leaf in leaves:
            vec = np.array(leaf["leaf_embedding"], dtype=np.float32)
            score = _cosine_sim(query_vec, vec)

            faiss_id = int(leaf.get("faiss_id", leaf.get("chunk_id", -1)))
            meta = self._meta_by_faiss.get(faiss_id, {})

            scored.append(
                RetrievedChunk(
                    score=score,
                    chunk_id=int(leaf.get("chunk_id", meta.get("chunk_id", -1))),
                    faiss_id=faiss_id,
                    text=str(leaf.get("text", meta.get("text", ""))),
                    page_numbers=list(
                        leaf.get("page_numbers", meta.get("page_numbers", []))
                    ),
                    token_count=int(
                        leaf.get("token_count", meta.get("token_count", 0))
                    ),
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[: min(top_k, len(scored))]


if __name__ == "__main__":
    # Small manual test hook (will only work if store + tree already exist).
    import argparse

    parser = argparse.ArgumentParser(description="Test hierarchical query retrieval.")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--store_root", type=str, default="/")
    parser.add_argument("--top_shortlisting_k", type=int, default=3)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    qr = QueryRetrieval(model_name=args.model_name, store_root=args.store_root)
    chunks, diag = qr.retrieve(
        query=args.query,
        top_shortlisting_k=args.top_shortlisting_k,
        top_k=args.top_k,
    )

    print("Diagnostics:", diag)
    for c in chunks:
        print(f"\nScore={c.score:.4f} | chunk_id={c.chunk_id} | pages={c.page_numbers}")
        print(c.text[:300], "...")

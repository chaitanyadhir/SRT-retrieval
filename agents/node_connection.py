"""
node_connection.py
------------------

Builds a lightweight, entity-based connection graph between leaf chunks in the
hierarchical tree (`faiss_store/tree.json`) without changing any existing
chunking / embedding / tree-creation logic.

Design goals:
  • Minimal dependencies (no heavy NLP stack).
  • Read-only on existing artefacts (tree.json + metadata.json).
  • Simple, explainable heuristics for "entities" and Connection Level (CL).

Outputs:
  • A JSON file `/faiss_store/node_connections.json` containing:
      - Per-chunk entities.
      - Chunk-to-chunk edges with:
          * shared_entities
          * edge_weight (number of shared entities)
          * cl (Connection Level: 1 = same parent, 2 = same grandparent, 3+ = higher)
"""

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# Optional progress bar support
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - safe fallback
    tqdm = None


DEFAULT_STORE_ROOT = "/"
STORE_DIR = "faiss_store"
TREE_FILE = "tree.json"
META_FILE = "metadata.json"
CONNECTIONS_FILE = "node_connections.json"


@dataclass
class ChunkNode:
    """Represents a leaf chunk plus its ancestor path in the tree."""

    chunk_id: int
    text: str
    node_id: str
    level: int
    ancestors: List[str]  # ordered from root to parent


class NodeConnectionBuilder:
    """
    Builds a chunk-to-chunk connection graph based on:
      1. Shared simple entities extracted from chunk text.
      2. Connection Level (CL) derived from the hierarchical tree structure.

    Usage
    -----
        builder = NodeConnectionBuilder(store_root="/path/to/repo")
        result = builder.build_connections()
    """

    def __init__(self, store_root: str = DEFAULT_STORE_ROOT):
        self.store_path = os.path.join(store_root, STORE_DIR)
        self._tree_path = os.path.join(self.store_path, TREE_FILE)
        self._meta_path = os.path.join(self.store_path, META_FILE)
        self._connections_path = os.path.join(self.store_path, CONNECTIONS_FILE)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_connections(self) -> Dict[str, Any]:
        """
        Main entry point.

        Steps:
          1. Load tree.json and flatten leaves + ancestor paths.
          2. Extract simple "entities" from each leaf's text.
          3. Build an entity index (entity -> set(chunk_ids)).
          4. For each pair of chunks sharing ≥1 entity, create an edge
             with:
               - shared_entities
               - edge_weight
               - cl (Connection Level from hierarchy).
          5. Persist the result to node_connections.json and return it.
        """
        logger.info(
            "[NodeConnection] Starting connection building from tree at %s",
            self._tree_path,
        )

        tree = self._load_tree()
        leaves = self._collect_leaves_with_ancestors(tree)
        logger.info("[NodeConnection] Collected %d leaf chunks from tree", len(leaves))

        if not leaves:
            raise ValueError("No leaf nodes found in tree.json")

        # 1. Entity extraction
        chunk_entities: Dict[int, List[str]] = {}
        entity_index: Dict[str, List[int]] = defaultdict(list)

        leaf_iter = leaves.values()
        if tqdm is not None:
            leaf_iter = tqdm(
                leaf_iter, desc="[NodeConnection] Extracting entities", unit="chunk"
            )

        for chunk in leaf_iter:
            entities = self._extract_entities(chunk.text)
            unique_entities = sorted(set(entities))
            chunk_entities[chunk.chunk_id] = unique_entities
            for ent in unique_entities:
                entity_index[ent].append(chunk.chunk_id)

        logger.info(
            "[NodeConnection] Extracted entities for %d chunks; unique entities: %d",
            len(chunk_entities),
            len(entity_index),
        )

        # 2. Build edges from shared entities
        edges: Dict[Tuple[int, int], Dict[str, Any]] = {}

        # Precompute ancestor paths by chunk_id for CL computation
        ancestors_by_chunk: Dict[int, List[str]] = {
            c.chunk_id: c.ancestors for c in leaves.values()
        }

        entity_items = entity_index.items()
        if tqdm is not None:
            entity_items = tqdm(
                entity_items,
                desc="[NodeConnection] Building shared-entity edges",
                unit="entity",
            )

        for entity, chunk_ids in entity_items:
            if len(chunk_ids) < 2:
                continue  # entity appears in only one chunk → no edge

            # Make deterministic and avoid duplicates by enforcing i < j
            sorted_ids = sorted(chunk_ids)
            for i in range(len(sorted_ids)):
                for j in range(i + 1, len(sorted_ids)):
                    c1 = sorted_ids[i]
                    c2 = sorted_ids[j]
                    key = (c1, c2)
                    if key not in edges:
                        edges[key] = {
                            "chunk_id_1": c1,
                            "chunk_id_2": c2,
                            "shared_entities": [],
                            "edge_weight": 0,
                            "cl": None,
                        }
                    edges[key]["shared_entities"].append(entity)
                    edges[key]["edge_weight"] += 1

        logger.info(
            "[NodeConnection] Built initial shared-entity edges: %d edges",
            len(edges),
        )

        # 3. Compute Connection Level (CL) for each edge
        edge_items = edges.items()
        if tqdm is not None:
            edge_items = tqdm(
                edge_items,
                desc="[NodeConnection] Computing connection levels",
                unit="edge",
            )

        for (c1, c2), edge in edge_items:
            cl = self._compute_connection_level(
                ancestors_by_chunk.get(c1, []),
                ancestors_by_chunk.get(c2, []),
            )
            edge["cl"] = cl

        # 4. Build final JSON structure
        connections = {
            "store_path": self.store_path,
            "tree_path": self._tree_path,
            "metadata_path": self._meta_path,
            "summary": {
                "num_chunks": len(leaves),
                "num_entities": len(entity_index),
                "num_edges": len(edges),
            },
            "chunks": {
                str(cid): {
                    "chunk_id": cid,
                    "entities": chunk_entities.get(cid, []),
                    "ancestors": ancestors_by_chunk.get(cid, []),
                }
                for cid in sorted(chunk_entities.keys())
            },
            "edges": list(edges.values()),
        }

        self._save_connections(connections)
        logger.info(
            "[NodeConnection] Connection graph built and saved to %s",
            self._connections_path,
        )
        return connections

    # ------------------------------------------------------------------
    # Tree & metadata helpers
    # ------------------------------------------------------------------

    def _load_tree(self) -> Dict[str, Any]:
        if not os.path.exists(self._tree_path):
            raise FileNotFoundError(
                f"tree.json not found at {self._tree_path}. "
                "Run TreeCreation.create_tree() first."
            )
        with open(self._tree_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _collect_leaves_with_ancestors(
        self, tree: Dict[str, Any]
    ) -> Dict[int, ChunkNode]:
        """
        Traverse the tree and collect all leaf nodes, tracking ancestor node_ids.
        Returns a dict: chunk_id -> ChunkNode
        """
        leaves: Dict[int, ChunkNode] = {}
        stack: List[Tuple[Dict[str, Any], List[str]]] = [
            (tree, [])
        ]  # (node, ancestors)

        while stack:
            node, ancestors = stack.pop()
            node_type = node.get("type")
            node_id = node.get("node_id", "unknown")

            if node_type == "leaf":
                chunk_id = int(node.get("chunk_id"))
                text = node.get("text", "")
                level = int(node.get("level", 0))
                leaves[chunk_id] = ChunkNode(
                    chunk_id=chunk_id,
                    text=text,
                    node_id=node_id,
                    level=level,
                    ancestors=ancestors.copy(),
                )
            else:
                # Internal node – push children with updated ancestors
                children = node.get("children", [])
                new_ancestors = ancestors + [node_id]
                for child in children:
                    stack.append((child, new_ancestors))

        return leaves

    # ------------------------------------------------------------------
    # Simple NLP helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_entities(text: str) -> List[str]:
        """
        Very simple "entity" extractor:
          • Tokenise on non-alphanumeric boundaries.
          • Lowercase.
          • Filter out very short tokens and a small stopword list.

        This is intentionally lightweight; you can later replace it with a
        proper NLP library (spaCy, etc.) without touching callers.
        """
        import re

        # Basic tokenisation
        tokens = re.split(r"[^A-Za-z0-9]+", text)
        tokens = [t.lower() for t in tokens if t]

        # Simple stopword list – can be extended
        stopwords = {
            "the",
            "and",
            "or",
            "of",
            "to",
            "a",
            "an",
            "in",
            "on",
            "for",
            "is",
            "are",
            "was",
            "were",
            "this",
            "that",
            "with",
            "as",
            "by",
            "it",
            "at",
            "from",
        }

        # Filter heuristics: min length 3, not purely digits, not stopword
        entities: List[str] = []
        for t in tokens:
            if len(t) < 3:
                continue
            if t in stopwords:
                continue
            if t.isdigit():
                continue
            entities.append(t)

        return entities

    # ------------------------------------------------------------------
    # CL computation & persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_connection_level(anc1: List[str], anc2: List[str]) -> int:
        """
        Compute Connection Level (CL) from two ancestor lists.

        Heuristic:
          - Find the deepest common ancestor index k.
          - Let d1 = len(anc1) - k - 1  (distance from chunk1's parent up to LCA)
          - Let d2 = len(anc2) - k - 1
          - CL = 1  if max(d1, d2) == 0  (same parent)
                2  if max(d1, d2) == 1  (same grandparent, different parents)
                3+ otherwise.
        If there is no common ancestor, returns a large CL (e.g., 99).
        """
        if not anc1 or not anc2:
            return 99

        max_common_index = -1
        for i, (a, b) in enumerate(zip(anc1, anc2)):
            if a == b:
                max_common_index = i
            else:
                break

        if max_common_index == -1:
            return 99

        d1 = len(anc1) - max_common_index - 1
        d2 = len(anc2) - max_common_index - 1
        dist = max(d1, d2)

        if dist <= 0:
            return 1
        if dist == 1:
            return 2
        return 3 + (dist - 2)

    def _save_connections(self, data: Dict[str, Any]) -> None:
        os.makedirs(self.store_path, exist_ok=True)
        with open(self._connections_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    """
    Manual CLI usage:

        python -m agents.node_connection
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    builder = NodeConnectionBuilder(
        store_root=os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    )
    builder.build_connections()
    logger.info("Node connections built successfully.")

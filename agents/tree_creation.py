"""
tree_creation.py
----------------
Takes the FAISS store produced by embed_chunks.py and builds a recursive
Agglomerative Clustering tree where:

  • Internal nodes  → centroid_embedding = mean of all descendant leaves
  • Leaf nodes      → leaf_embedding + original chunk text + metadata

The tree is serialised to /faiss_store/tree.json.

Automated depth / branching logic
----------------------------------
1. BisectingKMeans is used for recursive partitioning.
2. The resulting labels are used to build the tree.
2. The resulting linkage matrix is converted into a recursive tree.
3. Auto-pruning: sibling clusters whose centroids have cosine similarity
   > MERGE_SIMILARITY_THRESHOLD are fused into a single node (they are
   essentially the same topic).
4. Search hint: during retrieval you can skip an entire subtree when its
   cosine similarity to a query vector is below PRUNE_SIMILARITY_THRESHOLD.

Dependencies:
    pip install faiss-cpu sentence-transformers numpy scikit-learn
    (chunker.py and embed_chunks.py must be in the same folder)
"""

import os
import json
import uuid
import numpy as np
from typing import List, Dict, Any, Optional

from sklearn.cluster import BisectingKMeans
from sklearn.preprocessing import normalize as sk_normalize


# ── Tunable constants ────────────────────────────────────────────────────────

# distance_threshold for AgglomerativeClustering.
# Lower  → more, smaller clusters (deeper tree).
# Higher → fewer, larger clusters (shallower tree).
DISTANCE_THRESHOLD = 0.5

# If two sibling centroids are MORE similar than this, fuse them.
MERGE_SIMILARITY_THRESHOLD = 0.95

# Suggested runtime prune threshold (stored in tree metadata for consumers).
PRUNE_SIMILARITY_THRESHOLD = 0.30

# Where embed_chunks.py saved the store
DEFAULT_STORE_ROOT = "/"
STORE_DIR          = "faiss_store"
EMB_FILE           = "embeddings.npy"
META_FILE          = "metadata.json"
TREE_FILE          = "tree.json"


# ── Helpers ──────────────────────────────────────────────────────────────────

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _centroid(vecs: np.ndarray) -> np.ndarray:
    """Row-wise mean of a 2-D array."""
    return vecs.mean(axis=0)


# ─────────────────────────────────────────────────────────────────────────────

class TreeCreation:
    """
    Builds a recursive agglomerative tree from chunk embeddings.

    Parameters
    ----------
    store_root : str
        Root under which ``faiss_store/`` lives (produced by EmbedChunks).
    distance_threshold : float
        Passed to AgglomerativeClustering.  Controls granularity of top-level
        splits.  Tune this to get more or fewer top-level branches.
    merge_similarity_threshold : float
        Sibling nodes whose centroids are MORE similar than this are fused
        (auto-pruning of near-duplicate clusters).
    max_leaf_size : int
        If a cluster still contains more than this many chunks after the
        initial split, it is recursively split again using a tighter
        distance_threshold.  This prevents giant leaf clusters.
    min_leaf_size : int
        Clusters smaller than this are kept as-is (no further splitting).
    """

    def __init__(
        self,
        store_root: str = DEFAULT_STORE_ROOT,
        distance_threshold: float = DISTANCE_THRESHOLD,
        merge_similarity_threshold: float = MERGE_SIMILARITY_THRESHOLD,
        max_leaf_size: int = 10,
        min_leaf_size: int = 1,
    ):
        self.store_path               = os.path.join(store_root, STORE_DIR)
        self.distance_threshold       = distance_threshold
        self.merge_similarity_threshold = merge_similarity_threshold
        self.max_leaf_size            = max_leaf_size
        self.min_leaf_size            = min_leaf_size

        self._emb_path  = os.path.join(self.store_path, EMB_FILE)
        self._meta_path = os.path.join(self.store_path, META_FILE)
        self._tree_path = os.path.join(self.store_path, TREE_FILE)

    # ── Public API ────────────────────────────────────────────────────────────

    def create_tree(self) -> Dict[str, Any]:
        """
        Main entry point.  Loads embeddings & metadata from the FAISS store,
        clusters them agglomeratively, builds the recursive JSON tree, and
        saves it to ``/faiss_store/tree.json``.

        Returns
        -------
        dict
            The full tree as a Python dict (mirrors the saved JSON).
        """
        # ── 1. Load artefacts ─────────────────────────────────────────────
        embeddings, metadata = self._load_store()
        n = len(embeddings)
        print(f"[TreeCreation] Loaded {n} chunks.  Embedding dim = {embeddings.shape[1]}")

        if n == 0:
            raise ValueError("No embeddings found.  Run EmbedChunks.embed_chunks() first.")

        if n == 1:
            # Edge case: single chunk → tree is just one leaf
            tree = self._make_leaf(0, embeddings[0], metadata[0])
            self._save_tree(tree)
            return tree

        print(f"[TreeCreation] Running BisectingKMeans …")

        labels = self._agglomerative_labels(embeddings, self.distance_threshold)
        n_clusters = labels.max() + 1
        print(f"[TreeCreation] Partitioned into {n_clusters} clusters.")

        # ── 3. Recursively build tree ─────────────────────────────────────
        all_indices = np.arange(n)
        root = self._build_subtree(
            indices   = all_indices,
            labels    = labels,
            embeddings= embeddings,
            metadata  = metadata,
            level     = 0,
            node_id   = "root",
        )

        # ── 4. Attach search-hint metadata to root ────────────────────────
        root["_search_hints"] = {
            "prune_similarity_threshold" : PRUNE_SIMILARITY_THRESHOLD,
            "merge_similarity_threshold" : self.merge_similarity_threshold,
            "distance_threshold_used"    : self.distance_threshold,
            "total_chunks"               : n,
            "embedding_dim"              : int(embeddings.shape[1]),
        }

        # ── 5. Save ───────────────────────────────────────────────────────
        self._save_tree(root)
        self._print_summary(root)
        return root

    # ── Tree builders ─────────────────────────────────────────────────────────

    def _build_subtree(
        self,
        indices   : np.ndarray,
        labels    : np.ndarray,          # cluster label per index (local)
        embeddings: np.ndarray,
        metadata  : List[dict],
        level     : int,
        node_id   : str,
    ) -> Dict[str, Any]:
        """
        Recursively partition *indices* into children.
        *labels* must be an array aligned with *indices*.
        """
        unique_labels = np.unique(labels)

        # ── Base case: only one cluster or tiny group → make children leaves ──
        if len(unique_labels) == 1 or len(indices) <= self.min_leaf_size:
            # If small enough, emit a single leaf directly
            if len(indices) == 1:
                return self._make_leaf(
                    indices[0], embeddings[indices[0]], metadata[indices[0]],
                    level=level, node_id=node_id,
                )
            # Otherwise wrap multiple chunks in a thin internal node
            children = [
                self._make_leaf(
                    idx, embeddings[idx], metadata[idx],
                    level=level + 1,
                    node_id=f"{node_id}_leaf_{i}",
                )
                for i, idx in enumerate(indices)
            ]
            children = self._maybe_merge_siblings(children, level + 1)
            centroid  = _centroid(embeddings[indices])
            return {
                "node_id"           : node_id,
                "type"              : "internal",
                "level"             : level,
                "centroid_embedding": centroid.tolist(),
                "children"          : children,
            }

        # ── Recursive case: build one child per cluster label ─────────────
        children = []
        for lbl in unique_labels:
            mask         = labels == lbl
            child_indices = indices[mask]
            child_id      = f"{node_id}_{lbl}"

            if len(child_indices) == 1:
                # Single-member cluster → leaf directly
                child_node = self._make_leaf(
                    child_indices[0],
                    embeddings[child_indices[0]],
                    metadata[child_indices[0]],
                    level=level + 1,
                    node_id=f"{child_id}_leaf",
                )

            elif len(child_indices) <= self.max_leaf_size:
                # Small enough: group as leaves under an internal node
                sub_leaves = [
                    self._make_leaf(
                        idx, embeddings[idx], metadata[idx],
                        level=level + 2,
                        node_id=f"{child_id}_leaf_{k}",
                    )
                    for k, idx in enumerate(child_indices)
                ]
                sub_leaves = self._maybe_merge_siblings(sub_leaves, level + 2)
                child_centroid = _centroid(embeddings[child_indices])
                child_node = {
                    "node_id"           : child_id,
                    "type"              : "internal",
                    "level"             : level + 1,
                    "centroid_embedding": child_centroid.tolist(),
                    "children"          : sub_leaves,
                }

            else:
                # Too large → recurse with a tighter threshold
                tighter_threshold = self.distance_threshold * 0.75
                sub_labels = self._agglomerative_labels(
                    embeddings[child_indices], tighter_threshold
                )
                child_node = self._build_subtree(
                    indices    = child_indices,
                    labels     = sub_labels,
                    embeddings = embeddings,
                    metadata   = metadata,
                    level      = level + 1,
                    node_id    = child_id,
                )

            children.append(child_node)

        # Auto-prune near-identical sibling clusters
        children = self._maybe_merge_siblings(children, level + 1)

        centroid = _centroid(embeddings[indices])
        return {
            "node_id"           : node_id,
            "type"              : "internal",
            "level"             : level,
            "centroid_embedding": centroid.tolist(),
            "children"          : children,
        }

    # ── Node factories ────────────────────────────────────────────────────────

    @staticmethod
    def _make_leaf(
        global_idx : int,
        embedding  : np.ndarray,
        meta       : dict,
        level      : int = 0,
        node_id    : Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "node_id"        : node_id or f"leaf_{global_idx}",
            "type"           : "leaf",
            "level"          : level,
            "chunk_id"       : meta.get("chunk_id", global_idx),
            "faiss_id"       : meta.get("faiss_id", global_idx),
            "text"           : meta.get("text", ""),
            "page_numbers"   : meta.get("page_numbers", []),
            "token_count"    : meta.get("token_count", 0),
            "leaf_embedding" : embedding.tolist(),
        }

    # ── Auto-merge near-duplicate siblings ───────────────────────────────────

    def _maybe_merge_siblings(
        self,
        children : List[Dict[str, Any]],
        level    : int,
    ) -> List[Dict[str, Any]]:
        """
        Fuse pairs of sibling nodes whose centroids are cosine-similar
        above merge_similarity_threshold.  Runs a single pass (greedy).
        """
        if len(children) <= 1:
            return children

        def _get_centroid(node: dict) -> np.ndarray:
            key = "centroid_embedding" if node["type"] == "internal" else "leaf_embedding"
            return np.array(node[key], dtype=np.float32)

        merged  : List[Dict[str, Any]] = []
        used     = [False] * len(children)

        for i in range(len(children)):
            if used[i]:
                continue
            ci = _get_centroid(children[i])
            fused = [children[i]]
            used[i] = True

            for j in range(i + 1, len(children)):
                if used[j]:
                    continue
                cj = _get_centroid(children[j])
                if _cosine_similarity(ci, cj) > self.merge_similarity_threshold:
                    fused.append(children[j])
                    used[j] = True

            if len(fused) == 1:
                merged.append(fused[0])
            else:
                # Build a new internal node wrapping the fused siblings
                all_leaves  = self._collect_leaves(fused)
                all_embs    = np.array([lf["leaf_embedding"] for lf in all_leaves],
                                       dtype=np.float32)
                new_centroid = _centroid(all_embs)
                merged.append({
                    "node_id"           : f"merged_{uuid.uuid4().hex[:8]}",
                    "type"              : "internal",
                    "level"             : level,
                    "centroid_embedding": new_centroid.tolist(),
                    "children"          : fused,
                    "_auto_merged"      : True,
                })

        return merged

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _agglomerative_labels(self, embeddings: np.ndarray, dist_threshold: float) -> np.ndarray:
        """
        Modified for Large Documents:
        Uses BisectingKMeans for speed and memory efficiency on M2 Air.
        """
        n_samples = len(embeddings)
        
        # If we have a massive amount of data, force a specific branching factor
        # This prevents the "20,000 top-level clusters" problem.
        target_clusters = 10 if n_samples > 1000 else 2
        
        if n_samples < target_clusters:
            return np.arange(n_samples)

        # BisectingKMeans is O(N) and very fast on M2
        model = BisectingKMeans(
            n_clusters=target_clusters,
            init="k-means++",
            bisecting_strategy="biggest_inertia",
            random_state=42
        )
        return model.fit_predict(embeddings)

    @staticmethod
    def _collect_leaves(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Recursively collect all leaf nodes from a list of tree nodes."""
        leaves = []
        stack  = list(nodes)
        while stack:
            n = stack.pop()
            if n["type"] == "leaf":
                leaves.append(n)
            else:
                stack.extend(n.get("children", []))
        return leaves

    def _load_store(self):
        if not os.path.exists(self._emb_path):
            raise FileNotFoundError(
                f"embeddings.npy not found at {self._emb_path}. "
                "Run EmbedChunks.embed_chunks() first."
            )
        if not os.path.exists(self._meta_path):
            raise FileNotFoundError(
                f"metadata.json not found at {self._meta_path}. "
                "Run EmbedChunks.embed_chunks() first."
            )
        embeddings = np.load(self._emb_path).astype(np.float32)
        with open(self._meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        assert len(embeddings) == len(metadata), (
            "Mismatch: embeddings.npy and metadata.json have different lengths."
        )
        return embeddings, metadata

    def _save_tree(self, tree: dict):
        with open(self._tree_path, "w", encoding="utf-8") as f:
            json.dump(tree, f, indent=2, ensure_ascii=False)
        print(f"[TreeCreation] Tree saved → {self._tree_path}")

    def _print_summary(self, tree: dict):
        leaves = self._collect_leaves([tree])
        depth  = self._max_depth(tree)
        print("\n" + "=" * 58)
        print("  Agglomerative Tree Summary")
        print("=" * 58)
        print(f"  Total leaf nodes (chunks) : {len(leaves)}")
        print(f"  Tree max depth            : {depth}")
        top_children = len(tree.get("children", []))
        print(f"  Top-level branches        : {top_children}")
        print(f"  Embedding dim             : {len(leaves[0]['leaf_embedding']) if leaves else 'N/A'}")
        print(f"  Tree file                 : {self._tree_path}")
        print("=" * 58 + "\n")

    @staticmethod
    def _max_depth(node: dict) -> int:
        if node["type"] == "leaf":
            return node["level"]
        return max(TreeCreation._max_depth(c) for c in node.get("children", []))


# =============================================================================
# Sample Usage
# =============================================================================

if __name__ == "__main__":
    import sys
    import textwrap
    from semantic_chunker import Chunker
    from embedding import EmbedChunks

    # ── Config ────────────────────────────────────────────────────────────────
    PDF_PATH   = "sample.pdf"
    MODEL_NAME = "all-MiniLM-L6-v2"
    STORE_ROOT = "/"

    if len(sys.argv) > 1:
        PDF_PATH = sys.argv[1]

    # ── Step 1: Chunk ─────────────────────────────────────────────────────────
    print("─" * 58)
    print("Step 1 – Semantic chunking")
    print("─" * 58)
    chunker = Chunker(model_name=MODEL_NAME, breakpoint_percentile=75.0)
    chunks  = chunker.chunk_the_pdf(PDF_PATH)

    # ── Step 2: Embed & store ─────────────────────────────────────────────────
    print("\n" + "─" * 58)
    print("Step 2 – Embedding & FAISS storage")
    print("─" * 58)
    embedder = EmbedChunks(model_name=MODEL_NAME, store_root=STORE_ROOT)
    embedder.embed_chunks(chunks, overwrite=True)

    # ── Step 3: Build tree ────────────────────────────────────────────────────
    print("\n" + "─" * 58)
    print("Step 3 – Building Agglomerative Tree")
    print("─" * 58)
    tree_builder = TreeCreation(
        store_root               = STORE_ROOT,
        distance_threshold       = 0.5,    # tune: lower = deeper tree
        merge_similarity_threshold = 0.95, # fuse near-identical clusters
        max_leaf_size            = 10,     # max chunks before forcing a sub-split
    )
    tree = tree_builder.create_tree()

    # ── Step 4: Inspect the tree ──────────────────────────────────────────────
    print("\n" + "─" * 58)
    print("Step 4 – Tree preview (first 2 top-level branches)")
    print("─" * 58)

    def _preview_node(node: dict, indent: int = 0):
        pad = "  " * indent
        if node["type"] == "leaf":
            snippet = textwrap.shorten(node["text"], width=70)
            print(f"{pad}[LEAF  lv={node['level']}] chunk_id={node['chunk_id']} "
                  f"pages={node['page_numbers']}")
            print(f"{pad}         \"{snippet}\"")
        else:
            n_children = len(node.get("children", []))
            fused      = " (auto-merged)" if node.get("_auto_merged") else ""
            print(f"{pad}[NODE  lv={node['level']}] id={node['node_id']}"
                  f"  children={n_children}{fused}")
            if indent < 2:                       # only show 2 levels deep
                for child in node["children"]:
                    _preview_node(child, indent + 1)

    for branch in tree.get("children", [])[:2]:
        _preview_node(branch)
        print()

    # ── Step 5: Show how to load the tree for search / clustering ─────────────
    print("─" * 58)
    print("Step 5 – How to reload the tree later")
    print("─" * 58)
    tree_path = os.path.join(STORE_ROOT, STORE_DIR, "tree.json")
    print(f"""
  # Load the tree for retrieval or clustering:
  import json, numpy as np

  with open("{tree_path}") as f:
      tree = json.load(f)

  # Traverse to a leaf and get its embedding:
  leaf = tree["children"][0]["children"][0]
  vec  = np.array(leaf["leaf_embedding"], dtype=np.float32)

  # Search hint stored in root:
  hints = tree["_search_hints"]
  prune_threshold = hints["prune_similarity_threshold"]   # 0.30
""")
    print("[Done]")
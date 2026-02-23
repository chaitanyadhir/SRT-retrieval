"""
embed_chunks.py
---------------
Takes Chunk objects produced by chunker.py, embeds them using a
sentence-transformer model, and stores the resulting index + metadata
in a local FAISS store under  /faiss_store/

The stored artefacts are deliberately clustering-friendly:
  - Raw float32 embeddings (NOT inner-product normalised) so you can
    run K-Means, HDBSCAN, agglomerative clustering, etc. directly.
  - A FAISS IndexFlatL2 index for nearest-neighbour lookup.
  - A JSON metadata file that maps FAISS integer IDs back to full
    chunk information (text, pages, token count, embedding vector).

Directory layout created under <store_root>/
    faiss_store/
    ├── index.faiss          ← FAISS binary index
    ├── metadata.json        ← per-chunk metadata + raw embeddings
    └── embeddings.npy       ← (N, D) float32 numpy array – use this
                                directly for clustering

Dependencies:
    pip install faiss-cpu sentence-transformers numpy
    (chunker.py must be importable – keep both files in the same folder)
"""

import os
import json
import numpy as np
import faiss
from typing import List, Optional
from sentence_transformers import SentenceTransformer

# Import the Chunk dataclass from the sibling file
from semantic_chunker import Chunk


class EmbedChunks:
    """
    Embeds a list of :class:`~chunker.Chunk` objects and persists them
    in a local FAISS store that is ready for downstream clustering.

    Parameters
    ----------
    model_name : str
        Sentence-transformer model used for embedding.
        Must match (or be compatible with) the model used in Chunker so
        that vector spaces are consistent.
    store_root : str
        Root directory under which the ``faiss_store/`` folder is created.
        Defaults to the filesystem root so the store lives at /faiss_store.
    batch_size : int
        Sentences encoded per forward pass.
    """

    STORE_DIR_NAME = "faiss_store"
    INDEX_FILE     = "index.faiss"
    META_FILE      = "metadata.json"
    EMB_FILE       = "embeddings.npy"

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        store_root: str = "/",
        batch_size: int = 64,
    ):
        self.model      = SentenceTransformer(model_name)
        self.store_path = os.path.join(store_root, self.STORE_DIR_NAME)
        self.batch_size = batch_size

        # Resolved file paths
        self._index_path = os.path.join(self.store_path, self.INDEX_FILE)
        self._meta_path  = os.path.join(self.store_path, self.META_FILE)
        self._emb_path   = os.path.join(self.store_path, self.EMB_FILE)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_chunks(
        self,
        chunks: List[Chunk],
        overwrite: bool = False,
    ) -> np.ndarray:
        """
        Embed *chunks*, build a FAISS index, and persist everything to
        ``/faiss_store/``.

        Parameters
        ----------
        chunks : List[Chunk]
            Output of :meth:`~chunker.Chunker.chunk_the_pdf`.
        overwrite : bool
            If ``False`` (default) and a store already exists, new chunks
            are *appended* to the existing index + metadata.
            If ``True``, the store is wiped and rebuilt from scratch.

        Returns
        -------
        np.ndarray
            Shape ``(N, D)`` float32 matrix of chunk embeddings.
            Use this directly for clustering (K-Means, HDBSCAN, etc.).
        """
        if not chunks:
            print("[EmbedChunks] No chunks provided. Aborting.")
            return np.array([], dtype=np.float32)

        self._ensure_store_dir()

        # ── 1. Encode chunks ────────────────────────────────────────────
        texts = [chunk.text for chunk in chunks]
        print(f"[EmbedChunks] Encoding {len(texts)} chunks …")
        embeddings: np.ndarray = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False,   # keep raw L2 vectors for clustering
        ).astype(np.float32)

        dimension = embeddings.shape[1]
        print(f"[EmbedChunks] Embedding dimension: {dimension}")

        # ── 2. Load or create FAISS index ───────────────────────────────
        if overwrite and os.path.exists(self.store_path):
            import shutil
            print(f"[EmbedChunks] Overwrite=True: Wiping existing store directory: {self.store_path}")
            shutil.rmtree(self.store_path)
            # Re-ensure directory exists after deletion
            self._ensure_store_dir()

        if not overwrite and os.path.exists(self._index_path):
            print("[EmbedChunks] Existing FAISS index found – appending.")
            index, existing_meta = self._load_existing()
        else:
            print("[EmbedChunks] Creating new FAISS index (IndexFlatL2).")
            index         = faiss.IndexFlatL2(dimension)
            existing_meta = []

        # FAISS IDs for the new vectors start after existing ones
        start_faiss_id = index.ntotal

        # ── 3. Add embeddings to index ───────────────────────────────────
        index.add(embeddings)
        print(f"[EmbedChunks] FAISS index now contains {index.ntotal} vectors.")

        # ── 4. Build metadata records ────────────────────────────────────
        new_meta = []
        for local_i, chunk in enumerate(chunks):
            faiss_id = start_faiss_id + local_i
            record = {
                "faiss_id"    : faiss_id,
                "chunk_id"    : chunk.chunk_id,
                "text"        : chunk.text,
                "page_numbers": chunk.page_numbers,
                "token_count" : chunk.token_count,
                # Store embedding inline for easy retrieval / clustering
                # without having to touch the FAISS index directly
                "embedding"   : embeddings[local_i].tolist(),
            }
            new_meta.append(record)

        all_meta = existing_meta + new_meta

        # ── 5. Persist everything ────────────────────────────────────────
        self._save_index(index)
        self._save_metadata(all_meta)
        self._save_embeddings(all_meta)   # rebuild full .npy from all records

        print(f"[EmbedChunks] Store written to: {self.store_path}")
        self._print_summary(all_meta, index)

        return embeddings   # return only the *new* embeddings for this call

    # ------------------------------------------------------------------
    # Convenience loaders (for clustering pipelines)
    # ------------------------------------------------------------------

    def load_embeddings(self) -> np.ndarray:
        """
        Load the full ``(N, D)`` float32 embedding matrix from disk.
        Ideal for passing directly to a clustering algorithm.

        Returns
        -------
        np.ndarray  shape (N, D)
        """
        if not os.path.exists(self._emb_path):
            raise FileNotFoundError(f"No embeddings found at {self._emb_path}. "
                                    "Run embed_chunks() first.")
        arr = np.load(self._emb_path)
        print(f"[EmbedChunks] Loaded embeddings: {arr.shape}")
        return arr

    def load_metadata(self) -> List[dict]:
        """
        Load per-chunk metadata (text, page numbers, embedding, etc.).

        Returns
        -------
        List[dict]  – one dict per chunk, keyed by faiss_id
        """
        if not os.path.exists(self._meta_path):
            raise FileNotFoundError(f"No metadata found at {self._meta_path}. "
                                    "Run embed_chunks() first.")
        with open(self._meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_index(self) -> faiss.Index:
        """Return the raw FAISS index for nearest-neighbour search."""
        if not os.path.exists(self._index_path):
            raise FileNotFoundError(f"No FAISS index found at {self._index_path}. "
                                    "Run embed_chunks() first.")
        return faiss.read_index(self._index_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_store_dir(self):
        os.makedirs(self.store_path, exist_ok=True)

    def _load_existing(self):
        index = faiss.read_index(self._index_path)
        with open(self._meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return index, meta

    def _save_index(self, index: faiss.Index):
        faiss.write_index(index, self._index_path)
        print(f"[EmbedChunks] Saved FAISS index  → {self._index_path}")

    def _save_metadata(self, meta: List[dict]):
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"[EmbedChunks] Saved metadata     → {self._meta_path}")

    def _save_embeddings(self, meta: List[dict]):
        """Rebuild the flat .npy matrix from all metadata records."""
        matrix = np.array([r["embedding"] for r in meta], dtype=np.float32)
        np.save(self._emb_path, matrix)
        print(f"[EmbedChunks] Saved embeddings   → {self._emb_path}  shape={matrix.shape}")

    @staticmethod
    def _print_summary(meta: List[dict], index: faiss.Index):
        print("\n" + "=" * 55)
        print("  FAISS Store Summary")
        print("=" * 55)
        print(f"  Total chunks stored : {len(meta)}")
        print(f"  FAISS index size    : {index.ntotal} vectors")
        print(f"  Embedding dimension : {index.d}")
        pages = set(p for r in meta for p in r["page_numbers"])
        print(f"  Pages covered       : {sorted(pages)}")
        avg_tokens = sum(r["token_count"] for r in meta) / max(len(meta), 1)
        print(f"  Avg tokens/chunk    : {avg_tokens:.1f}")
        print("=" * 55 + "\n")


# =============================================================================
# Sample Usage
# =============================================================================

if __name__ == "__main__":
    import sys
    import textwrap
    from chunker import Chunker

    # ── Configuration ────────────────────────────────────────────────────────
    PDF_PATH   = "sample.pdf"   # ← change to your PDF path
    MODEL_NAME = "all-MiniLM-L6-v2"
    STORE_ROOT = "/"            # FAISS store will be created at /faiss_store/

    if len(sys.argv) > 1:
        PDF_PATH = sys.argv[1]

    # ── Step 1 : chunk the PDF (from chunker.py) ─────────────────────────────
    print("─" * 55)
    print("Step 1 – Semantic chunking")
    print("─" * 55)

    chunker = Chunker(
        model_name=MODEL_NAME,
        breakpoint_percentile=75.0,
        min_chunk_sentences=2,
        max_chunk_sentences=50,
    )
    chunks = chunker.chunk_the_pdf(PDF_PATH)

    # ── Step 2 : embed chunks & store in FAISS ───────────────────────────────
    print("\n" + "─" * 55)
    print("Step 2 – Embedding & FAISS storage")
    print("─" * 55)

    embedder = EmbedChunks(
        model_name=MODEL_NAME,
        store_root=STORE_ROOT,
        batch_size=64,
    )

    new_embeddings = embedder.embed_chunks(chunks, overwrite=True)

    # ── Step 3 : reload for downstream clustering demo ───────────────────────
    print("\n" + "─" * 55)
    print("Step 3 – Reload & ready for clustering")
    print("─" * 55)

    # This matrix is what you pass to KMeans / HDBSCAN / etc.
    X = embedder.load_embeddings()   # shape (N, D) float32
    meta = embedder.load_metadata()  # list of dicts with text + page info

    print(f"\n  X.shape  = {X.shape}   ← pass directly to clustering")
    print(f"  len(meta)= {len(meta)}  ← rich metadata aligned with X rows\n")

    # Quick clustering preview using sklearn KMeans
    try:
        from sklearn.cluster import KMeans

        n_clusters = min(5, len(chunks))
        print(f"  Quick KMeans preview with {n_clusters} clusters:")
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        labels = km.fit_predict(X)

        for cluster_id in range(n_clusters):
            members = [meta[i] for i, l in enumerate(labels) if l == cluster_id]
            sample_text = members[0]["text"][:120].replace("\n", " ") if members else ""
            print(f"\n  Cluster {cluster_id} ({len(members)} chunks)")
            print(f"    Sample: {textwrap.fill(sample_text + '...', width=65, subsequent_indent='            ')}")

    except ImportError:
        print("  (Install scikit-learn to see the clustering preview)")

    print("\n[Done]")
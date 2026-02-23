"""
chunker.py
----------
Semantic chunking of PDF documents using sentence embeddings and
cosine-similarity breakpoint detection.

Dependencies:
    pip install pymupdf sentence-transformers numpy scikit-learn
"""

import re
import numpy as np
import fitz  # PyMuPDF
from dataclasses import dataclass, field
from typing import List
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    """Represents a single semantic chunk extracted from a PDF."""
    chunk_id: int
    text: str
    page_numbers: List[int] = field(default_factory=list)
    token_count: int = 0


class Chunker:
    """
    Performs semantic chunking on a PDF file.

    The pipeline:
      1. Extract raw text (with page tracking) via PyMuPDF.
      2. Split text into sentences.
      3. Embed every sentence with a lightweight sentence-transformer model.
      4. Compute consecutive cosine-similarity scores.
      5. Detect semantic "breakpoints" where similarity drops below a
         percentile threshold.
      6. Merge sentences between breakpoints into final chunks.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        breakpoint_percentile: float = 75.0,
        min_chunk_sentences: int = 2,
        max_chunk_sentences: int = 50,
    ):
        """
        Parameters
        ----------
        model_name : str
            HuggingFace sentence-transformer model to use for embeddings.
        breakpoint_percentile : float
            Percentile of similarity-drop scores used to set the breakpoint
            threshold. Lower → more chunks; higher → fewer, larger chunks.
        min_chunk_sentences : int
            Minimum number of sentences allowed in a single chunk.
        max_chunk_sentences : int
            Hard cap on sentences per chunk (prevents runaway merges).
        """
        self.model = SentenceTransformer(model_name)
        self.breakpoint_percentile = breakpoint_percentile
        self.min_chunk_sentences = min_chunk_sentences
        self.max_chunk_sentences = max_chunk_sentences

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_the_pdf(self, pdf_path: str) -> List[Chunk]:
        """
        Main entry point. Reads the PDF at *pdf_path* and returns a list
        of semantically coherent :class:`Chunk` objects.

        Parameters
        ----------
        pdf_path : str
            Absolute or relative path to the PDF file.

        Returns
        -------
        List[Chunk]
            Ordered list of chunks, each carrying its text and the page
            numbers it was drawn from.
        """
        # Step 1 – extract text with page metadata
        sentences, sentence_pages = self._extract_sentences(pdf_path)

        if not sentences:
            print("[Chunker] No text could be extracted from the PDF.")
            return []

        print(f"[Chunker] Extracted {len(sentences)} sentences from '{pdf_path}'.")

        # Step 2 – embed sentences
        embeddings = self._embed(sentences)

        # Step 3 – find semantic breakpoints
        breakpoints = self._find_breakpoints(embeddings)

        # Step 4 – build chunks
        chunks = self._build_chunks(sentences, sentence_pages, breakpoints)

        print(f"[Chunker] Created {len(chunks)} semantic chunks.")
        return chunks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_sentences(self, pdf_path: str):
        """
        Extract all text from the PDF and split into sentences.

        Returns
        -------
        sentences : List[str]
        sentence_pages : List[int]   # 1-based page number for each sentence
        """
        raw_pages: List[tuple] = []  # (page_number, text)

        with fitz.open(pdf_path) as doc:
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text")
                if text.strip():
                    raw_pages.append((page_num, text))

        sentences: List[str] = []
        sentence_pages: List[int] = []

        for page_num, text in raw_pages:
            page_sentences = self._split_into_sentences(text)
            sentences.extend(page_sentences)
            sentence_pages.extend([page_num] * len(page_sentences))

        return sentences, sentence_pages

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """Naive but robust sentence splitter using regex."""
        # Normalise whitespace
        text = re.sub(r"\s+", " ", text).strip()
        # Split on sentence-ending punctuation followed by whitespace + capital
        raw = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'\(])", text)
        return [s.strip() for s in raw if len(s.strip()) > 10]

    def _embed(self, sentences: List[str]) -> np.ndarray:
        """Return a (N, D) embedding matrix for all sentences."""
        return self.model.encode(sentences, show_progress_bar=True,
                                 batch_size=64, convert_to_numpy=True)

    def _find_breakpoints(self, embeddings: np.ndarray) -> List[int]:
        """
        Return indices *i* such that a new chunk should start at sentence i+1.
        """
        if len(embeddings) < 2:
            return []

        # Compute cosine similarity between each consecutive pair
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity(
                embeddings[i].reshape(1, -1),
                embeddings[i + 1].reshape(1, -1)
            )[0][0]
            similarities.append(sim)

        similarities = np.array(similarities)

        # Similarity *drops* signal topic changes
        drops = 1.0 - similarities
        threshold = np.percentile(drops, self.breakpoint_percentile)

        breakpoints = [i for i, d in enumerate(drops) if d >= threshold]
        return breakpoints

    def _build_chunks(
        self,
        sentences: List[str],
        sentence_pages: List[int],
        breakpoints: List[int],
    ) -> List[Chunk]:
        """Merge sentences into chunks using detected breakpoints."""
        breakpoint_set = set(breakpoints)
        chunks: List[Chunk] = []

        current_sentences: List[str] = []
        current_pages: List[int] = []

        for i, (sent, page) in enumerate(zip(sentences, sentence_pages)):
            current_sentences.append(sent)
            if page not in current_pages:
                current_pages.append(page)

            # Flush chunk when: breakpoint hit, or max size reached
            at_breakpoint = (i in breakpoint_set)
            at_max = (len(current_sentences) >= self.max_chunk_sentences)
            is_last = (i == len(sentences) - 1)

            if (at_breakpoint or at_max or is_last):
                # Respect min_chunk_sentences: if too short, keep accumulating
                # (unless we're at the very end)
                if len(current_sentences) >= self.min_chunk_sentences or is_last:
                    text = " ".join(current_sentences)
                    chunk = Chunk(
                        chunk_id=len(chunks),
                        text=text,
                        page_numbers=list(current_pages),
                        token_count=len(text.split()),
                    )
                    chunks.append(chunk)
                    current_sentences = []
                    current_pages = []

        return chunks


# =============================================================================
# Sample Usage
# =============================================================================

if __name__ == "__main__":
    import sys
    import textwrap

    # ── Configuration ────────────────────────────────────────────────────────
    PDF_PATH = "sample.pdf"   # ← change this to your PDF path

    if len(sys.argv) > 1:
        PDF_PATH = sys.argv[1]

    # ── Instantiate ──────────────────────────────────────────────────────────
    chunker = Chunker(
        model_name="all-MiniLM-L6-v2",   # fast, lightweight model
        breakpoint_percentile=75.0,        # tune: lower = more chunks
        min_chunk_sentences=2,
        max_chunk_sentences=50,
    )

    # ── Run ──────────────────────────────────────────────────────────────────
    chunks = chunker.chunk_the_pdf(PDF_PATH)

    # ── Display results ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  Total chunks created: {len(chunks)}")
    print("=" * 60)

    for chunk in chunks:
        print(f"\n--- Chunk {chunk.chunk_id} | Pages: {chunk.page_numbers} | ~{chunk.token_count} words ---")
        preview = textwrap.fill(chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""), width=72)
        print(preview)

    print("\n[Done]")
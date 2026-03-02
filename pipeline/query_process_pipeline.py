import logging
from typing import Any, Dict, List

from agents.query_retrieval import QueryRetrieval, RetrievedChunk

logger = logging.getLogger("QueryProcessPipeline")


class QueryProcessPipeline:
    """
    Thin orchestration layer for query-time retrieval.

    This mirrors the style of `data_processing_pipeline.py` but is focused on
    running the hierarchical query retrieval over an already-built tree.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        store_root: str = "/",
    ):
        self.model_name = model_name
        self.store_root = store_root

    def run(
        self,
        query: str,
        top_shortlisting_k: int,
        top_k: int,
    ) -> Dict[str, Any]:
        """
        Execute the query retrieval pipeline and return a serialisable dict.
        """
        logger.info(
            "Running QueryProcessPipeline – query='%s', top_shortlisting_k=%d, top_k=%d",
            query,
            top_shortlisting_k,
            top_k,
        )

        engine = QueryRetrieval(
            model_name=self.model_name,
            store_root=self.store_root,
        )

        chunks, diagnostics = engine.retrieve(
            query=query,
            top_shortlisting_k=top_shortlisting_k,
            top_k=top_k,
        )

        logger.info(
            "QueryProcessPipeline completed. shortlisted_leaf_count=%d, returned_chunk_count=%d",
            diagnostics.get("shortlisted_leaf_count", 0),
            diagnostics.get("returned_chunk_count", 0),
        )

        # Convert RetrievedChunk objects into plain dictionaries for JSON.
        chunk_dicts: List[Dict[str, Any]] = [
            {
                "score": c.score,
                "chunk_id": c.chunk_id,
                "faiss_id": c.faiss_id,
                "text": c.text,
                "page_numbers": c.page_numbers,
                "token_count": c.token_count,
            }
            for c in chunks
        ]

        return {
            "query": query,
            "diagnostics": diagnostics,
            "chunks": chunk_dicts,
        }

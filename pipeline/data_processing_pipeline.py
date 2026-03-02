import logging
import os
import sys
import time

# Ensure the agents directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "agents"))

from embedding import EmbedChunks
from node_connection import NodeConnectionBuilder
from semantic_chunker import Chunker
from tree_creation import TreeCreation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("SRT_Pipeline")


def main():
    """
    Orchestrates the SRT pipeline:
    1. Semantic Chunking
    2. Embedding & Storage
    3. Tree Creation
    4. Node Connection Graph Building
    """
    logger.info("Starting SRT Pipeline execution")
    pipeline_start_time = time.time()

    # 1. Configuration
    pdf_filename = "Mahabharata (Unabridged in English).pdf"
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pdf_path = os.path.join(repo_root, "corpus", pdf_filename)
    faiss_store_root = repo_root  # Store will be at repo_root/faiss_store

    if not os.path.exists(pdf_path):
        logger.error(f"PDF file not found at: {pdf_path}")
        return

    # 2. Semantic Chunking
    logger.info(f"--- Stage 1: Semantic Chunking ---")
    chunking_start_time = time.time()

    try:
        chunker = Chunker(
            model_name="all-MiniLM-L6-v2",
            breakpoint_percentile=75.0,
            min_chunk_sentences=2,
            max_chunk_sentences=50,
        )
        logger.info(f"Processing PDF: {pdf_filename}")
        chunks = chunker.chunk_the_pdf(pdf_path)

        chunking_duration = time.time() - chunking_start_time
        logger.info(f"Semantic Chunking completed in {chunking_duration:.2f} seconds.")
        logger.info(f"Total chunks created: {len(chunks)}")
    except Exception as e:
        logger.exception(f"Error during Semantic Chunking: {e}")
        return

    # 3. Embedding & Storage
    logger.info(f"--- Stage 2: Embedding & FAISS Storage ---")
    embedding_start_time = time.time()

    try:
        embedder = EmbedChunks(
            model_name="all-MiniLM-L6-v2", store_root=faiss_store_root, batch_size=64
        )
        logger.info(f"Embedding {len(chunks)} chunks and saving to FAISS...")
        # overwrite=True to ensure a fresh start for the pipeline run if needed
        embeddings = embedder.embed_chunks(chunks, overwrite=True)

        embedding_duration = time.time() - embedding_start_time
        logger.info(
            f"Embedding & Storage completed in {embedding_duration:.2f} seconds."
        )
    except Exception as e:
        logger.exception(f"Error during Embedding: {e}")
        return

    # 4. Tree Creation
    logger.info(f"--- Stage 3: Tree Creation ---")
    tree_start_time = time.time()

    try:
        tree_creator = TreeCreation(
            store_root=faiss_store_root,
            distance_threshold=0.5,
            merge_similarity_threshold=0.95,
            max_leaf_size=10,
        )
        logger.info("Building Agglomerative Tree from FAISS store...")
        result = tree_creator.create_tree()

        tree_duration = time.time() - tree_start_time
        logger.info(f"Tree Creation completed in {tree_duration:.2f} seconds.")
        logger.info(f"Tree saved to /faiss_store/tree.json")
    except Exception as e:
        logger.exception(f"Error during Tree Creation: {e}")
        return

    # 5. Node Connection Graph
    logger.info(f"--- Stage 4: Node Connections ---")
    connections_start_time = time.time()

    try:
        node_builder = NodeConnectionBuilder(store_root=faiss_store_root)
        connections = node_builder.build_connections()

        connections_duration = time.time() - connections_start_time
        logger.info(f"Node Connections built in {connections_duration:.2f} seconds.")
        logger.info(f"Node connections saved to {node_builder._connections_path}")
    except Exception as e:
        logger.exception(f"Error during Node Connection building: {e}")
        return

    # 6. Summary
    total_duration = time.time() - pipeline_start_time
    logger.info("=" * 50)
    logger.info("SRT Pipeline Execution Summary")
    logger.info("-" * 50)
    logger.info(f"Stage 1 (Chunking):     {chunking_duration:8.2f}s")
    logger.info(f"Stage 2 (Embedding):    {embedding_duration:8.2f}s")
    logger.info(f"Stage 3 (Tree Creation):{tree_duration:8.2f}s")
    logger.info(f"Stage 4 (Node Connect.):{connections_duration:8.2f}s")
    logger.info("-" * 50)
    logger.info(f"Total Pipeline Time:    {total_duration:8.2f}s")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()

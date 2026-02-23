import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def generate_cluster_projection(emb_path, meta_path, output_path):
    """
    Generates a 2D projection of chunk embeddings colored by cluster.
    """
    if not os.path.exists(emb_path) or not os.path.exists(meta_path):
        print(f"Error: Data files not found.")
        return

    print("[ClusterProjection] Loading embeddings and metadata...")
    X = np.load(emb_path)
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    # Extract top-level cluster ID from faiss_id or similar if available, 
    # for now we'll just color by index range as a proxy for the sequence 
    # unless we want to load the tree labels.
    # To keep it simple and fast, we'll use a gradient based on chunk_id.
    chunk_ids = [m.get("chunk_id", 0) for m in meta]

    print(f"[ClusterProjection] Running t-SNE on {len(X)} points...")
    # Use a subset if data is too massive, but 20k is usually okay on M2.
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    X_2d = tsne.fit_transform(X)

    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=chunk_ids, cmap='viridis', s=1, alpha=0.5)
    plt.colorbar(scatter, label='Chunk ID Sequence')
    plt.title("2D Projection of Chunk Embeddings (t-SNE)")
    plt.xlabel("t-SNE components 1")
    plt.ylabel("t-SNE components 2")
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[ClusterProjection] Saved embedding projection to {output_path}")


if __name__ == "__main__":
    import os
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    emb_path = os.path.join(repo_root, "faiss_store", "embeddings.npy")
    meta_path = os.path.join(repo_root, "faiss_store", "metadata.json")
    output_dir = os.path.join(repo_root, "utils", "graphs", "Visual")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "embedding_projection.png")
    generate_cluster_projection(emb_path, meta_path, output_path)


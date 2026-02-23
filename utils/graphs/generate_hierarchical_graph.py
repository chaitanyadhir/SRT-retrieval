import os
import json
import networkx as nx
import matplotlib.pyplot as plt
from networkx.drawing.nx_pydot import graphviz_layout

def generate_hierarchical_graph(tree_path, output_path, max_depth=5):
    """
    Generates a hierarchical tree visualization using NetworkX and Matplotlib.
    Limited to max_depth for performance on large trees.
    """
    if not os.path.exists(tree_path):
        print(f"Error: Tree file not found at {tree_path}")
        return

    print(f"[HierarchicalGraph] Loading tree from {tree_path} (this may take a moment)...")
    with open(tree_path, 'r', encoding='utf-8') as f:
        tree = json.load(f)

    G = nx.DiGraph()
    
    def add_edges(node, current_depth=0):
        if current_depth >= max_depth:
            return
        
        node_id = node.get("node_id")
        if node.get("type") == "internal":
            for child in node.get("children", []):
                child_id = child.get("node_id")
                G.add_edge(node_id, child_id)
                add_edges(child, current_depth + 1)

    print("[HierarchicalGraph] Building graph from tree...")
    add_edges(tree)

    def hierarchy_pos(G, root=None, width=1., vert_gap=0.2, vert_loc=0, xcenter=0.5):
        """
        Custom O(N) hierarchical layout.
        """
        if not nx.is_tree(G):
            # Fallback to spring if not a tree (though SRT result should be a tree)
            return nx.spring_layout(G)

        if root is None:
            if isinstance(G, nx.DiGraph):
                root = next(iter(nx.topological_sort(G)))
            else:
                root = next(iter(G))

        def _hierarchy_pos(G, node, left=0., right=1., depth=0, pos=None):
            if pos is None:
                pos = {node: (xcenter, vert_loc)}
            else:
                pos[node] = ((left + right) / 2, vert_loc - depth * vert_gap)
            
            children = list(G.neighbors(node))
            if children:
                width = (right - left) / len(children)
                for i, child in enumerate(children):
                    _hierarchy_pos(G, child, left + i * width, left + (i + 1) * width, depth + 1, pos)
            return pos

        return _hierarchy_pos(G, root)

    print("[HierarchicalGraph] Computing O(N) hierarchical layout...")
    pos = hierarchy_pos(G, root="root")

    plt.figure(figsize=(25, 15))
    # Draw internal nodes and edges
    nx.draw(G, pos, with_labels=False, node_size=10, node_color="skyblue", edge_color="gray", alpha=0.3, arrows=False)
    
    plt.title("SRT Tree Hierarchical Structure (O(N) Layout)")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[HierarchicalGraph] Saved fast tree structure graph to {output_path}")



if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tree_path = os.path.join(repo_root, "faiss_store", "tree.json")
    output_path = os.path.join(repo_root, "utils", "graphs", "Visual", "tree_structure.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    generate_hierarchical_graph(tree_path, output_path)


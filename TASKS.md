## Goal

Define a simple, non-invasive pipeline on top of the existing HDE tree that:
- Extracts basic triples and entities per chunk.
- Connects chunks to other chunks via shared entities.
- Assigns a **Connection Level (CL)** based on the HDE hierarchy (parent / grandparent / etc.).
- Allows selecting one leaf chunk and automatically retrieving all related chunks according to CL rules.

No existing logic should be changed; this should be an additive layer.

---

## Concepts

- **Chunk**: The smallest text unit already produced by your current pipeline (leaf node in HDE tree).
- **Parent / Grandparent / Ancestors**: Higher-level nodes in the HDE tree that group chunks.
- **Entity**: A “thing” mentioned in a chunk (person, object, topic, keyword phrase, etc.).
- **Triple**: `(subject, relation, object)` extracted from a chunk using basic NLP (no heavy custom models).
- **Chunk-to-chunk edge**: A link between two chunks that share at least one entity (or strongly related phrase).
- **Connection Level (CL)**:
  - **CL = 1**: Chunks under the **same parent**.
  - **CL = 2**: Chunks that share the **same grandparent** (but different parents).
  - **CL = 3+**: Chunks that only meet at higher ancestors (great‑grandparent, etc.).

---

## High-Level Approach

1. **Read HDE Tree**
   - Use the existing hierarchical structure you already generate.
   - For each chunk (leaf):
     - Store: `chunk_id`, `parent_id`, `grandparent_id`, full ancestor path, and text.

2. **Extract Basic NLP Features Per Chunk**
   - For each chunk’s text:
     - Extract **entities**:
       - Use simple tools like:
         - NER (e.g., spaCy: PERSON, ORG, GPE, etc.).
         - Noun phrases and key noun tokens.
       - Normalize entities:
         - Lowercase.
         - Strip punctuation.
         - Optionally lemmatize.
     - Extract **triples**:
       - Use simple dependency patterns, e.g.:
         - `subject` = nominal subject (nsubj).
         - `relation` = main verb/auxiliary.
         - `object` = direct object (dobj) or prepositional object.
       - If dependency parsing is overkill, start with:
         - `(main_noun_phrase_1, main_verb, main_noun_phrase_2)` where available.
   - Persist per chunk:
     - `chunk_id`
     - `entities: List[str]`
     - `triples: List[(subj, rel, obj)]`

3. **Build an Entity Index**
   - Create a mapping:
     - `entity -> set(chunk_ids)`
   - This lets you quickly find all chunks that mention the same entity.

4. **Create Chunk–Chunk Edges via Shared Entities**
   - For each entity:
     - Get all `chunk_ids` that mention this entity.
     - For each pair of chunks `(ci, cj)` under that entity:
       - Add an **undirected edge** `ci <-> cj` labeled with:
         - `entity`
         - `edge_weight` (e.g., number of shared entities between `ci` and `cj`).
   - Store this as a **chunk graph**:
     - Nodes: chunks.
     - Edges: shared-entity connections.

5. **Assign Connection Levels (CL) from the Hierarchy**
   - For each pair of chunks `(ci, cj)` that are connected (have an edge):
     - Compare their ancestor metadata:
       - If `parent(ci) == parent(cj)`: **CL = 1**.
       - Else if `grandparent(ci) == grandparent(cj)`: **CL = 2**.
       - Else:
         - Walk up the ancestor chains until you find the **lowest common ancestor (LCA)**.
         - Define **CL = depth distance**:
           - Example: if they first meet at great‑grandparent level, assign **CL = 3**.
   - For convenience, you can also precompute and store for each chunk:
     - `cl_to_other_chunks: Dict[target_chunk_id, CL]`
   - Important: **CL is about the tree**, not the embeddings. We are layering a symbolic / structural notion on top of your existing HDE.

6. **Group Leaf Chunks (e.g., in sets of 10)**
   - Assume your pipeline already gives you a set of final chunks (say 10 per result).
   - For each such group (batch of 10):
     - For each chunk in the group, you have:
       - Its entities.
       - Its ancestor path.
       - Its CL relationships to other chunks.
   - Optionally store:
     - `group_id -> [chunk_ids]`
   - This helps when you want to “expand” a selected chunk across its group and related groups.

7. **Selection Behavior (What Happens When 1 Chunk Is Selected)**
   - When the user (or downstream logic) **selects a chunk** `c_selected`:
     - **Step 1 – Include its group**:
       - Add **all chunks in the same 10-chunk group** to the result set.
     - **Step 2 – Include CL‑1 neighbors**:
       - Add all **chunks under the same parent** as `c_selected` (CL = 1), even if they are not in the same 10-chunk group.
     - **Step 3 – Optional higher CL expansion**:
       - If desired, you can also include:
         - CL = 2 neighbors (same grandparent).
         - CL = 3+ neighbors (same higher ancestors).
       - This can be controlled via a parameter like:
         - `max_cl = 1` (only siblings).
         - `max_cl = 2` (siblings and cousin chunks).
   - Add a filter:
     - Only include neighbors that share **at least one entity** with `c_selected` (or with any chunk in the initial group).
     - This keeps the expansion semantically tight.

---

## Step-by-Step Implementation Plan (Minimal Invasiveness)

### Phase 1 – Data Access & Representation

1. **Expose HDE Tree Structure**
   - Identify the existing object / function that returns the HDE tree.
   - Create a helper layer (e.g., `hierarchy_view.py`) that:
     - Iterates through all leaf nodes (chunks).
     - Builds a list of:
       - `chunk_id`
       - `text`
       - `parent_id`
       - `grandparent_id`
       - `ancestor_path: [root_id, ..., parent_id, chunk_id]`

2. **Define Data Classes / Schemas**
   - Define simple Python dataclasses or typed dicts:
     - `ChunkInfo`
     - `ChunkNLPInfo`
     - `ChunkGraph`
   - Keep this **read-only** w.r.t. your existing structures; this is just an overlay.

### Phase 2 – NLP Extraction

3. **Implement a Basic NLP Extractor**
   - Introduce a module (e.g., `chunk_nlp.py`) that:
     - Accepts a list of `ChunkInfo`.
     - Runs:
       - spaCy (or similar) pipelines for NER + POS + dependency.
     - Produces `ChunkNLPInfo` with:
       - `entities`
       - `triples`
   - Keep this modular so you can swap/upgrade the NLP later.

4. **Normalize and Filter Entities**
   - Implement simple normalization:
     - Lowercase, trim whitespace.
     - Remove very short tokens (e.g., `a`, `an`, `the`).
   - Optional: maintain a small list of stop-entities to ignore (e.g., generic words like “video”, “chapter” if too common).

### Phase 3 – Chunk Graph & Connection Levels

5. **Build the Entity Index**
   - From all `ChunkNLPInfo`, create:
     - `entity_to_chunks: Dict[str, Set[chunk_id]]`.

6. **Build the Chunk–Chunk Graph**
   - For each entity:
     - For each pair in `entity_to_chunks[entity]`:
       - Increment the weight on edge `(ci, cj)` by 1 (or by some function of entity importance).
   - Store edges as:
     - `edges[(ci, cj)] = {"weight": w, "entities": [e1, e2, ...]}`.

7. **Compute Connection Level (CL) Per Edge**
   - For each edge `(ci, cj)`:
     - Use their ancestor paths to find the **lowest common ancestor**.
     - Compute a numeric **CL**:
       - If `parent` is LCA → CL = 1.
       - If `grandparent` is LCA → CL = 2.
       - Else → CL = 3+.
   - Persist as:
     - `edges[(ci, cj)]["cl"] = cl_value`.

8. **Optional Precomputation of Neighbor Lists**
   - For each chunk:
     - Build a list of neighbors grouped by CL:
       - `neighbors[cl] = [chunk_ids]`.
   - This makes selective expansion at query-time very fast.

### Phase 4 – Selection & Retrieval Logic

9. **Define the Selection API**
   - Implement a function like:
     - `select_related_chunks(selected_chunk_id, max_cl=1, require_shared_entity=True) -> List[chunk_id]`
   - Behavior:
     - Start with:
       - All chunks in the same 10-chunk group as `selected_chunk_id`.
     - Then expand:
       - Include all neighbors with `CL <= max_cl`.
       - If `require_shared_entity`:
         - Only include neighbors that share at least one entity with:
           - The selected chunk, or
           - Any chunk already in the selection set.

10. **Integrate Without Mutating Existing Behavior**
   - Do **not** change how chunks or embeddings are currently created.
   - Only add:
     - New modules.
     - New optional steps after your current retrieval / generation.
   - For example:
     - After you compute initial top‑N chunks using embeddings:
       - Call `select_related_chunks` on each candidate chunk to optionally expand the result set.

---

## How to Keep It Easy and Incremental

- **Stage 1 (MVP)**
  - Only use:
    - Entities (no triples yet).
    - CL = 1 (same parent) and group-of-10 expansion.
  - This already gives:
    - Simple chunk–chunk explainability.
    - Sibling chunk retrieval based on shared entities.

- **Stage 2**
  - Add CL = 2 and CL = 3+.
  - Allow a parameter `max_cl` to control how “wide” you expand.

- **Stage 3**
  - Add triple extraction:
    - Use triples for:
      - Better understanding of relationships.
      - Finer-grained filters (e.g., only include chunks connected via certain relation verbs).

- **Stage 4**
  - Visualize the chunk graph:
    - Nodes = chunks.
    - Edges = shared-entity links with CL as color / thickness.
  - This can plug into your existing visualization tools under `utils/graphs`.

---

## Summary

- We **keep the current HDE and embedding pipeline intact**.
- On top of it, we:
  - Extract per-chunk entities and simple triples.
  - Build an entity-based chunk graph.
  - Compute a **Connection Level (CL)** from the hierarchy.
  - Implement selection logic so that picking one chunk automatically brings in:
    - Its 10-chunk group.
    - Sibling and ancestor-related chunks, controlled by CL.
- The work can be done in small, safe phases without breaking existing functionality.


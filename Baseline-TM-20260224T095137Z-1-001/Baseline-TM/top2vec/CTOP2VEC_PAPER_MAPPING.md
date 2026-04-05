# CTop2Vec Paper Fidelity Mapping

Primary source: `top2vec/2024.findings-emnlp.790.pdf`  
Secondary source: `ddangelov/Top2Vec` implementation (`https://github.com/ddangelov/Top2Vec`).

## 0) Dual-Source Reconciliation Rule

- If paper specifies behavior/hyperparameter explicitly -> paper value is enforced.
- If paper omits implementation detail -> follow original Top2Vec repository behavior.
- Runner preserves original Top2Vec contextual pipeline and only enforces paper overrides where explicitly stated.

## 1) Paper -> Code Mapping

### Section 3.1 (Contextual token embeddings, chunk vectors, topic vectors)
- Paper step: contextual token embeddings with MPNet, then sliding-window chunk embeddings.
- Code:
  - `top2vec` package: `top2vec.top2vec.Top2Vec.__init__(contextual_top2vec=True)`
  - Token embeddings: `top2vec.embedding.contextual_token_embeddings(...)`
  - Chunk vectors: `top2vec.embedding.sliding_window_average(window_size=50, stride=40)`
- Runner usage:
  - `top2vec/run_ctop2vec_baseline.py` -> `fit_ctop2vec(...)` constructs `Top2Vec(contextual_top2vec=True, embedding_model=...)`.

### Section 3.2 (Topic discovery by clustering)
- Paper step: UMAP then HDBSCAN on chunk/document vectors to form topic regions.
- Code:
  - UMAP/HDBSCAN in `top2vec.top2vec.Top2Vec.compute_topics(...)`
  - Contextual defaults used by Top2Vec path:
    - UMAP: `n_neighbors=50`, `n_components=5`, `metric='euclidean'`
    - HDBSCAN: `min_cluster_size=15`

### Section 3.3 (Topic assignment for document tokens)
- Paper equations:
  - Eq(1): document-level topic frequency from token-topic assignments
  - Eq(2): mean token-topic score per topic
  - Eq(3): normalized frequency
  - Eq(4): combined topic score = normalized frequency * mean score
- Code:
  - `top2vec.top2vec.Top2Vec.calculate_documents_topic_distributions(...)`
  - This function computes topic counts, normalized frequencies, mean token-topic distances, and multiplies them into document-topic scores.

### Section 3.4 (Topic labels/words)
- Paper step: derive topic words from topic vectors in shared embedding space.
- Code:
  - `top2vec.top2vec.Top2Vec._find_topic_words_and_scores(...)`
  - Runner export:
    - `top_words_10/15/20/25.txt`
    - `beta.npy` via `build_beta(...)`.

## 2) Paper Hyperparameters (Table 8) -> Runner

From Table 8:
- `embedding_model = all-mpnet-base-v2`
- `min_count = 50`
- `window_size = 50`
- `stride = 40`
- `smoothing_window_size = 3`
- `umap_n_neighbors = 50`
- `umap_n_components = 5`
- `hdbscan_min_cluster_size = 15`

Applied in runner:
- `--paper_fidelity` (default `True`) enforces:
  - `embedding_model=all-mpnet-base-v2`
  - `min_count=50`
  - `c_top2vec_smoothing_window=3`
  - disables input truncation (`max_doc_chars`) and `auto_20ng_safety`
- `window_size=50`, `stride=40`, UMAP/HDBSCAN values are already used in the contextual Top2Vec implementation path.

## 3) Differences from Original Top2Vec Defaults

- Original contextual Top2Vec default smoothing window is `5`.
- Paper uses smoothing window `3`.
- Runner now enforces `3` under paper-fidelity mode.
- Runner also enforces Table 8 values for embedding model and min-count.

## 4) Integration Scope

- Modified only inside `top2vec/` runner and this mapping file.
- Dataset/evaluation framework interfaces are unchanged.
- Output artifacts keep baseline format (`theta`, `beta`, top-word files, metrics JSON).

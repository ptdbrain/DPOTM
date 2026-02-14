from itertools import combinations
from typing import Iterable, List, Sequence

import numpy as np


def build_topic_sentences(topic_descriptions, top_words: List[List[str]]) -> List[str]:
    sentences: List[str] = []
    for k, words in enumerate(top_words):
        description = str(topic_descriptions.get(k, "")).strip()
        if not description:
            description = f"topic {k}"
        words_text = ", ".join(words)
        sentences.append(
            f"Topic {description} ch\u1EE9a c\u00E1c top words g\u1ED3m: {words_text}."
        )
    return sentences


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norms + 1e-12)


def select_top_k_topics(
    doc_embeddings: np.ndarray,
    topic_embeddings: np.ndarray,
    top_k: int = 2,
) -> np.ndarray:
    if top_k <= 0:
        raise ValueError("top_k must be >= 1")
    doc_emb = np.asarray(doc_embeddings, dtype=np.float32)
    topic_emb = np.asarray(topic_embeddings, dtype=np.float32)
    if doc_emb.ndim != 2 or topic_emb.ndim != 2:
        raise ValueError("doc_embeddings and topic_embeddings must be 2D arrays")
    if doc_emb.shape[1] != topic_emb.shape[1]:
        raise ValueError("Embedding dimensions must match")
    if topic_emb.shape[0] == 0:
        raise ValueError("topic_embeddings must contain at least 1 topic")

    k = min(int(top_k), int(topic_emb.shape[0]))
    sims = _normalize_rows(doc_emb) @ _normalize_rows(topic_emb).T
    top_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
    top_scores = np.take_along_axis(sims, top_idx, axis=1)
    order = np.argsort(-top_scores, axis=1)
    return np.take_along_axis(top_idx, order, axis=1)


def is_positive_pair(
    topics_a: Sequence[int], topics_b: Sequence[int], min_shared: int = 1
) -> bool:
    if int(min_shared) <= 0:
        raise ValueError("min_shared must be >= 1")
    shared = len(set(topics_a) & set(topics_b))
    return shared >= int(min_shared)


def label_document_pairs(
    doc_top_topics: Sequence[Sequence[int]],
    pairs: Iterable[Sequence[int]] = None,
    min_shared: int = 1,
):
    if pairs is None:
        pair_iter = combinations(range(len(doc_top_topics)), 2)
    else:
        pair_iter = pairs

    labels = []
    for i, j in pair_iter:
        label = (
            "positive"
            if is_positive_pair(doc_top_topics[i], doc_top_topics[j], min_shared=min_shared)
            else "negative"
        )
        labels.append({"doc_i": int(i), "doc_j": int(j), "label": label})
    return labels

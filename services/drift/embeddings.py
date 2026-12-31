"""Lazy singleton sentence-transformers embedding & semantic cluster utilities.

Privacy contract:
  - Only embeds explicitly permitted, already-redacted text.
  - Never enables raw content capture or reconstructs missing prompts.
  - Embeddings are treated as potentially sensitive vectors and never returned via REST APIs.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

_model_lock = threading.Lock()
_loaded_models: dict[str, Any] = {}


def get_embedding_model(model_name: str) -> Any:
    """Load each sentence-transformers model at most once per process."""
    with _model_lock:
        if model_name in _loaded_models:
            return _loaded_models[model_name]
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device="cpu")
        _loaded_models[model_name] = model
        return model


def embed_texts(texts: list[str], *, model_name: str) -> list[list[float]]:
    """Compute normalized CPU embeddings for sanitized prompt texts."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [[float(x) for x in row] for row in vectors]


def fit_spherical_kmeans(
    embeddings: np.ndarray,
    *,
    num_clusters: int = 5,
    max_iter: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic cosine/spherical k-means clustering implemented in pure NumPy.

    Returns `(centroids, cluster_assignments)`.
    """
    n_samples = embeddings.shape[0]
    k = max(1, min(num_clusters, n_samples))
    rng = np.random.default_rng(seed)

    # Normalize vectors for cosine similarity.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe = embeddings / np.where(norms == 0.0, 1.0, norms)

    # Deterministic k-means++-style seeding starting from fixed RNG.
    init_idx = rng.choice(n_samples, size=k, replace=False)
    centroids = safe[init_idx].copy()

    labels = np.zeros(n_samples, dtype=np.int32)
    for _ in range(max_iter):
        sims = safe @ centroids.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cid in range(k):
            members = safe[labels == cid]
            if members.shape[0] == 0:
                continue
            mean_vec = members.mean(axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroids[cid] = mean_vec / norm if norm > 0.0 else centroids[cid]

    return centroids, labels


def assign_clusters(
    embeddings: np.ndarray,
    centroids: np.ndarray,
    *,
    min_similarity: float | None = None,
) -> np.ndarray:
    """Assign new embeddings to their nearest baseline centroid by cosine similarity.

    When `min_similarity` is provided, vectors whose maximum cosine similarity falls below
    the threshold are labeled `-1` (mapped to the `__unseen__` out-of-distribution bucket).
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe = embeddings / np.where(norms == 0.0, 1.0, norms)
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    safe_c = centroids / np.where(c_norms == 0.0, 1.0, c_norms)
    sims = safe @ safe_c.T
    labels = np.argmax(sims, axis=1)
    if min_similarity is not None:
        max_sims = np.max(sims, axis=1)
        labels = np.where(max_sims < min_similarity, -1, labels)
    return labels

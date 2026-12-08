"""Candidate edges: exact kNN for a full build, the record's kNN by key for an incremental one.

Every edge carries the exact cosine of two unit-norm vectors, computed here from the vectors
themselves, so a stored edge never depends on how an index scores (``cosinesimil`` and
``innerproduct`` spaces answer different scales). An edge is kept at or above ``min_cosine``
(the lowest cut of the profile) and ordered ``a < b``. An incremental edge on the record takes its
cosine from the distance the statement computed (``1 - <=>`` on the stored vectors).

Docs: FAISS ``IndexFlatIP`` and ``Index.search``
(https://github.com/facebookresearch/faiss/wiki/Getting-started).
The GPU build uses the same index through ``faiss.index_cpu_to_gpu`` when the faiss build has it;
the result is the same exact search either way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.domain.near_dup import order_pair
from src.domain.similarity import clamp_cosine


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.repos.vector_search import Neighbour

# Rows searched per FAISS call: bounds the (batch x n) score block in memory.
SEARCH_BATCH = 4096


def unit_rows(vectors: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """float32, L2-normalised rows (a zero row stays zero and links to nothing)."""
    mat = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > 0, mat / np.where(norms > 0, norms, 1.0), 0.0).astype(np.float32)


def _flat_index(dim: int, *, use_gpu: bool) -> Any:
    import faiss

    index = faiss.IndexFlatIP(dim)
    if use_gpu and hasattr(faiss, 'StandardGpuResources'):
        return faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
    return index


def exact_edges(
    ids: Sequence[int],
    mat: np.ndarray,
    *,
    k: int,
    min_cosine: float,
    use_gpu: bool = False,
) -> list[tuple[int, int, float]]:
    """Every pair among ``ids`` whose cosine is at or above ``min_cosine``, found through each
    row's ``k`` nearest neighbours (self excluded). ``mat`` rows follow ``ids`` and are unit norm.

    Deterministic: the search is exact and the edges are deduplicated and sorted.
    """
    if len(ids) < 2:
        return []
    index = _flat_index(mat.shape[1], use_gpu=use_gpu)
    index.add(mat)
    width = min(k + 1, len(ids))
    found: dict[tuple[int, int], float] = {}
    for start in range(0, len(ids), SEARCH_BATCH):
        scores, neighbours = index.search(mat[start : start + SEARCH_BATCH], width)
        for row, (row_scores, row_neighbours) in enumerate(zip(scores, neighbours, strict=True)):
            source = ids[start + row]
            for score, other in zip(row_scores, row_neighbours, strict=True):
                if other < 0 or score < min_cosine or ids[other] == source:
                    continue
                found[order_pair(source, ids[other])] = clamp_cosine(score)
    return sorted((a, b, s) for (a, b), s in found.items())


def neighbour_edges(
    neighbours: Sequence[Neighbour], min_cosine: float
) -> list[tuple[int, int, float]]:
    """The edges of the record's neighbours at or above ``min_cosine`` (cosine ``1 - distance``)."""
    found: dict[tuple[int, int], float] = {}
    for n in neighbours:
        cosine = clamp_cosine(1.0 - n.distance)
        if cosine >= min_cosine and n.key != n.other_key:
            found[order_pair(n.key, n.other_key)] = cosine
    return sorted((a, b, s) for (a, b), s in found.items())

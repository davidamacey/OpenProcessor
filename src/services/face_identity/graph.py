"""Exact face similarity: the edges of the batch grouping and the reference faces a face is near.

Run R1 measured the grouping on the exact graph of every pair at the floor
(``scripts/research/face_grouping/grouping.py`` ``build_graph``: ``faiss.IndexFlatIP.range_search``),
so the product uses the same exact search and loses no recall to an approximate index. faiss is
imported when first used, as ``src/services/near_duplicates/candidates.py`` does
(https://github.com/facebookresearch/faiss/wiki/Getting-started; ``range_search`` returns the
results of query ``q`` at ``lims[q]:lims[q + 1]``,
https://github.com/facebookresearch/faiss/wiki/Special-operations-on-indexes#range-search).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.domain.face_merge import FaceEdges
from src.domain.job_failure import JobFailedError


MAX_GROUPING_FACES = 1_000_000
"""The most faces one exact grouping holds (about 2 GB of float32 vectors); a larger project fails
the job with :class:`TooManyFacesError` until an approximate path is measured."""
QUERY_CHUNK = 4096
"""Query rows per range search, so the answer of one call stays bounded."""


class TooManyFacesError(JobFailedError):
    """The project holds more faces than one exact grouping takes (the job's ``error_code``)."""

    def __init__(self, n: int) -> None:
        super().__init__(
            'too_many_faces', f'{n} faces exceed the exact grouping bound of {MAX_GROUPING_FACES}'
        )


def _flat_index(x: np.ndarray) -> Any:
    import faiss

    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    return index


def face_edges(vectors: np.ndarray, floor: float) -> FaceEdges:
    """Every pair of rows with cosine at least ``floor`` (L2-normalised rows), once, ``i < j``."""
    n = len(vectors)
    if n > MAX_GROUPING_FACES:
        raise TooManyFacesError(n)
    if n < 2:
        empty = np.zeros(0, dtype=np.int64)
        return FaceEdges(empty, empty.copy(), np.zeros(0, dtype=np.float32))
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = _flat_index(x)
    parts_i, parts_j, parts_s = [], [], []
    for lo in range(0, n, QUERY_CHUNK):
        lims, sim, nbr = index.range_search(x[lo : lo + QUERY_CHUNK], float(floor))
        rows = lo + np.repeat(np.arange(len(lims) - 1), np.diff(lims).astype(np.int64))
        nbr = nbr.astype(np.int64)
        keep = rows < nbr
        parts_i.append(rows[keep])
        parts_j.append(nbr[keep])
        parts_s.append(sim[keep].astype(np.float32))
    return FaceEdges(np.concatenate(parts_i), np.concatenate(parts_j), np.concatenate(parts_s))


@dataclass(frozen=True)
class ReferenceHits:
    """For query ``q``, the reference rows at ``ref[lims[q]:lims[q + 1]]`` with their cosine."""

    lims: np.ndarray
    ref: np.ndarray
    sim: np.ndarray

    def of(self, q: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = int(self.lims[q]), int(self.lims[q + 1])
        return self.ref[lo:hi], self.sim[lo:hi]


def reference_hits(queries: np.ndarray, refs: np.ndarray, floor: float) -> ReferenceHits:
    """Every reference face at cosine ``floor`` or above of each query face (exact). A face's best
    person is the person of its best allowed hit (R1's ``best_person``: the best cosine over the
    person's reference faces); a face with no hit is below ``floor`` for every person."""
    n = len(queries)
    if n == 0 or len(refs) == 0:
        return ReferenceHits(
            np.zeros(n + 1, dtype=np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
        )
    index = _flat_index(np.ascontiguousarray(refs, dtype=np.float32))
    q = np.ascontiguousarray(queries, dtype=np.float32)
    counts, refs_out, sims_out = [], [], []
    for lo in range(0, n, QUERY_CHUNK):
        lims, sim, nbr = index.range_search(q[lo : lo + QUERY_CHUNK], float(floor))
        counts.append(np.diff(lims).astype(np.int64))
        refs_out.append(nbr.astype(np.int64))
        sims_out.append(sim.astype(np.float32))
    lims_all = np.concatenate([[0], np.cumsum(np.concatenate(counts))]).astype(np.int64)
    return ReferenceHits(lims_all, np.concatenate(refs_out), np.concatenate(sims_out))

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
"""The most faces one exact grouping holds; the job counts them before it reads a vector and fails
with :class:`TooManyFacesError` above it, until an approximate path is measured (card question 4).
At the bound a run holds about 12 GB beside the edges: the vectors read (2 GB of float32 plus
their array objects), the stacked rows, the gated copy and faiss's copy (2 GB each) and the merge's
float64 group sums (4 GB)."""
MAX_GROUPING_EDGES = 20_000_000
"""The most edges one exact grouping holds. The merge keeps a heap entry and two neighbour-set
entries per edge: measured at about 415 bytes per edge at peak (2,000,371 edges among 20,000 faces
merged into one person, ``ru_maxrss``, 22 November 2026), so the bound is about 8.3 GB beside the
vectors. The edges grow with the square of the largest person (k faces of one person give about
k*k/2 edges), so a person of about 6,300 faces reaches it, whatever the library's size. The count
is checked after each query chunk's range search returns, so the run fails with
:class:`TooManyFaceEdgesError` before the merge allocates anything; the edges kept so far and the
answer of that one chunk (at most ``QUERY_CHUNK`` rows times the faces) are held when it fails.
The job then ends once (a :class:`JobFailedError` is not resumed) instead of an OOM kill that the
resume budget would retry."""
QUERY_CHUNK = 4096
"""Query rows per range search: the unit at which the edge count is checked."""


class TooManyFacesError(JobFailedError):
    """The project holds more faces than one exact grouping takes (the job's ``error_code``)."""

    def __init__(self, n: int) -> None:
        super().__init__(
            'too_many_faces', f'{n} faces exceed the exact grouping bound of {MAX_GROUPING_FACES}'
        )


class TooManyFaceEdgesError(JobFailedError):
    """The faces hold more similar pairs than one exact grouping takes (the job's ``error_code``)."""

    def __init__(self, n: int) -> None:
        super().__init__(
            'too_many_face_edges',
            f'more than {n} face pairs exceed the exact grouping bound of {MAX_GROUPING_EDGES}',
        )


def within_face_bound(n: int) -> None:
    """:class:`TooManyFacesError` when ``n`` faces are past :data:`MAX_GROUPING_FACES`."""
    if n > MAX_GROUPING_FACES:
        raise TooManyFacesError(n)


def _flat_index(x: np.ndarray) -> Any:
    import faiss

    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    return index


def face_edges(vectors: np.ndarray, floor: float) -> FaceEdges:
    """Every pair of rows with cosine at least ``floor`` (L2-normalised rows), once, ``i < j``.
    Raises :class:`TooManyFaceEdgesError` once the pairs counted so far pass
    :data:`MAX_GROUPING_EDGES`, checked after each query chunk's range search has returned."""
    n = len(vectors)
    if n < 2:
        empty = np.zeros(0, dtype=np.int64)
        return FaceEdges(empty, empty.copy(), np.zeros(0, dtype=np.float32))
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = _flat_index(x)
    parts_i, parts_j, parts_s = [], [], []
    total = 0
    for lo in range(0, n, QUERY_CHUNK):
        lims, sim, nbr = index.range_search(x[lo : lo + QUERY_CHUNK], float(floor))
        rows = lo + np.repeat(np.arange(len(lims) - 1), np.diff(lims).astype(np.int64))
        nbr = nbr.astype(np.int64)
        keep = rows < nbr
        total += int(keep.sum())
        if total > MAX_GROUPING_EDGES:
            raise TooManyFaceEdgesError(total)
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

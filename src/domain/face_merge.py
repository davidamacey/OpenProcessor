"""Merge-only average linkage of faces, with the rules that keep a person's decisions.

Promoted from run R1's measured method (``scripts/research/face_grouping/heldout.py``, ``_Merger``
and ``merge_average``; ``docs/research/face_identity_eval.md`` lines 15-21): groups merge best
first while their average pair cosine is at least the floor, and a group is never split. The
similarity of two groups is the dot product of their vector sums over the product of their sizes.
A pair of groups whose average reaches the floor holds at least one pair of faces at the floor, so
only the edges at the floor (``FaceEdges``, made by the caller with an exact range search) need be
followed; without tags the partition equals ``scipy.cluster.hierarchy.linkage(method='average')``
cut by ``fcluster`` at distance ``1 - floor``.

Each row may carry three tags. Two groups never merge when they share a photo (two faces of one
photo are never one person, note line 18), when they are anchored to two different persons (a
merge of persons is a person's act), or when one is anchored to a person the other refused (a
``face_rejected`` claim). Pure: numpy and the standard library.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence


@dataclass(frozen=True)
class FaceEdges:
    """The pairs of rows at the floor or above: ``i < j``, with their cosine."""

    i: np.ndarray
    j: np.ndarray
    sim: np.ndarray

    def __post_init__(self) -> None:
        if not len(self.i) == len(self.j) == len(self.sim):
            msg = 'face edges: i, j and sim differ in length'
            raise ValueError(msg)
        if len(self.i) and not bool(np.all(self.i < self.j)):
            msg = 'face edges: every pair is written once, with i < j'
            raise ValueError(msg)


class _Merger:
    """State of one run: a best-first heap of group pairs with versioned entries (a stale entry is
    dropped when popped) and the group sums."""

    def __init__(
        self,
        vectors: np.ndarray,
        edges: FaceEdges,
        floor: float,
        photo: Sequence[int] | None,
        anchor: Mapping[int, int],
        refused: Mapping[int, Collection[int]],
    ) -> None:
        n = len(vectors)
        self.floor = floor
        self.sums = np.asarray(vectors, dtype=np.float64).copy()
        self.size = np.ones(n, dtype=np.int64)
        self.version = np.zeros(n, dtype=np.int64)
        self.alive = np.ones(n, dtype=bool)
        self.parent = np.arange(n)
        self.photos = None if photo is None else [{int(p)} for p in photo]
        self.anchor = dict(anchor)
        self.refused = {row: set(persons) for row, persons in refused.items() if persons}
        self.nbrs: list[set[int]] = [set() for _ in range(n)]
        self.heap: list[tuple[float, int, int, int, int]] = []
        for i, j, s in zip(edges.i.tolist(), edges.j.tolist(), edges.sim.tolist(), strict=True):
            self.nbrs[i].add(j)
            self.nbrs[j].add(i)
            self.heap.append((-s, i, j, 0, 0))
        heapq.heapify(self.heap)

    def _stale(self, a: int, b: int, va: int, vb: int) -> bool:
        return (
            not (self.alive[a] and self.alive[b]) or self.version[a] != va or self.version[b] != vb
        )

    def _blocked(self, a: int, b: int) -> bool:
        if self.photos is not None and not self.photos[a].isdisjoint(self.photos[b]):
            return True
        pa, pb = self.anchor.get(a), self.anchor.get(b)
        if pa is not None and pb is not None and pa != pb:
            return True
        return (pa is not None and pa in self.refused.get(b, ())) or (
            pb is not None and pb in self.refused.get(a, ())
        )

    def _absorb(self, a: int, b: int) -> int:
        if (self.size[b], -b) > (self.size[a], -a):
            a, b = b, a
        self.sums[a] += self.sums[b]
        self.size[a] += self.size[b]
        self.alive[b] = False
        self.parent[b] = a
        self.version[a] += 1
        if self.photos is not None:
            self.photos[a] |= self.photos[b]
        if a not in self.anchor and b in self.anchor:
            self.anchor[a] = self.anchor[b]
        if b in self.refused:
            self.refused.setdefault(a, set()).update(self.refused.pop(b))
        return a

    def _relink(self, a: int, b: int) -> None:
        for c in (self.nbrs[a] | self.nbrs[b]) - {a, b}:
            self.nbrs[c].discard(a)
            self.nbrs[c].discard(b)
            self.nbrs[c].add(a)
            self.nbrs[a].add(c)
            avg = float(self.sums[a] @ self.sums[c]) / float(self.size[a] * self.size[c])
            if avg >= self.floor:
                lo, hi = (a, c) if a < c else (c, a)
                heapq.heappush(
                    self.heap, (-avg, lo, hi, int(self.version[lo]), int(self.version[hi]))
                )
        self.nbrs[a].discard(b)

    def run(self) -> np.ndarray:
        while self.heap:
            _, a, b, va, vb = heapq.heappop(self.heap)
            if self._stale(a, b, va, vb) or self._blocked(a, b):
                continue
            keep = self._absorb(a, b)
            self._relink(keep, b if keep == a else a)
        return self._labels()

    def _labels(self) -> np.ndarray:
        parent = self.parent
        for i in range(len(parent)):
            root = i
            while parent[root] != root:
                root = parent[root]
            parent[i] = root
        return np.unique(parent, return_inverse=True)[1].astype(np.int64)


def merge_average(
    vectors: np.ndarray,
    edges: FaceEdges,
    floor: float,
    *,
    photo: Sequence[int] | None = None,
    anchor: Mapping[int, int] | None = None,
    refused: Mapping[int, Collection[int]] | None = None,
) -> np.ndarray:
    """Group labels (0 to groups - 1) of L2-normalised rows.

    ``photo`` is one photo key per row (the same-photo rule); ``anchor`` maps a row to the person a
    person placed it in; ``refused`` maps a row to the persons it was rejected from. A row absent
    from ``anchor`` or ``refused`` carries no such tag.
    """
    if len(vectors) == 0:
        return np.zeros(0, dtype=np.int64)
    if photo is not None and len(photo) != len(vectors):
        msg = 'merge_average: one photo per row'
        raise ValueError(msg)
    return _Merger(
        np.ascontiguousarray(vectors, dtype=np.float32),
        edges,
        floor,
        photo,
        anchor or {},
        refused or {},
    ).run()


def reference_rows(vectors: np.ndarray, rows: np.ndarray, limit: int | None) -> np.ndarray:
    """At most ``limit`` rows of a group: farthest-first from the face nearest the group mean
    (R1's reference faces, note line 38)."""
    if limit is None or len(rows) <= limit:
        return rows
    sub = vectors[rows]
    chosen = [int(np.argmax(sub @ sub.mean(axis=0)))]
    nearest = sub @ sub[chosen[0]]
    while len(chosen) < limit:
        nxt = int(np.argmin(nearest))
        chosen.append(nxt)
        nearest = np.maximum(nearest, sub @ sub[nxt])
    return np.asarray(rows[np.array(chosen)])

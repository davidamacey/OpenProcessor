"""Split a node of the loop's partition tree into children.

Within :data:`MAX_AHC_MEMBERS` this is complete-linkage cosine AHC cut into exactly
``branching`` groups; above it, whose full pairwise matrix (about 8 * n^2 bytes) would not
fit, a seeded k-means on L2-normalized vectors. Neither writes to the datastore: the tree
lives in the job record. Members are fitted in sorted id order, so the result depends on the
ids, the vectors, ``seed`` and ``path`` only, never on input order. The vectors are read from
the bound project's primary item space (``embedding_space``), the space the clustering ran on.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from src.config.project_context import current_project_id
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.vector_stream import read_vectors_by_keys
from src.db.session import async_session_factory, project_tx
from src.domain.loop_tree import seed_int


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.embedding_spaces import ResolvedSpace

KMEANS_N_INIT = 4
AHC_LINKAGE = 'complete'
AHC_METRIC = 'cosine'
MAX_AHC_MEMBERS = 8000
"""Above this a node is split by k-means: the AHC pairwise matrix would be over 500 MB."""
MIN_SPLIT_MEMBERS = 4


@dataclass(frozen=True)
class SplitResult:
    children: list[list[str]]
    """Sorted member ids per child, ordered by each child's smallest id (this fixes the
    child paths). Empty when the node cannot be split into at least two children."""
    unplaced: list[str]
    """Members with no embedding: in no child."""
    method: Literal['ahc', 'kmeans']


async def fetch_embeddings(ids: Sequence[str], *, space: ResolvedSpace) -> dict[str, Any]:
    """``{crop_id: embedding}`` read from the vector table of ``space`` (the project's primary item
    space), for the ids that have one: the ids become keys once, then the vectors are read by key."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, ids)
        vectors = await read_vectors_by_keys(
            session, project, table=space.vector_table, dim=space.dim, keys=list(keys.values())
        )
    return {crop_id: vectors[key] for crop_id, key in keys.items() if key in vectors}


def _kmeans_labels(matrix: np.ndarray, *, k: int, random_state: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = matrix / np.where(norms == 0, 1.0, norms)
    fitted = KMeans(n_clusters=k, random_state=random_state, n_init=KMEANS_N_INIT).fit_predict(unit)
    return np.asarray(fitted)


async def _kmeans_groups(
    placed: list[str], vectors: list[Any], *, branching: int, seed: int, path: str
) -> dict[Any, list[str]]:
    matrix = np.asarray(vectors, dtype=np.float32)
    distinct = len(np.unique(matrix, axis=0))
    if distinct < 2:
        return {}
    labels = await asyncio.to_thread(
        _kmeans_labels, matrix, k=min(branching, distinct), random_state=seed_int(seed, path)
    )
    groups: dict[Any, list[str]] = {}
    for crop_id, label in zip(placed, labels, strict=True):
        groups.setdefault(int(label), []).append(crop_id)
    return groups


def _ahc_labels(matrix: np.ndarray, *, k: int) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    clusterer = AgglomerativeClustering(n_clusters=k, linkage=AHC_LINKAGE, metric=AHC_METRIC)
    return np.asarray(clusterer.fit_predict(matrix))


async def _ahc_groups(
    placed: list[str], vectors: list[Any], *, branching: int
) -> dict[Any, list[str]]:
    matrix = np.asarray(vectors, dtype=np.float32)
    labels = await asyncio.to_thread(_ahc_labels, matrix, k=branching)
    groups: dict[Any, list[str]] = {}
    for crop_id, label in zip(placed, labels, strict=True):
        groups.setdefault(int(label), []).append(crop_id)
    return groups


async def split_node(
    ids: Sequence[str],
    embeddings: Mapping[str, Any],
    *,
    branching: int,
    seed: int,
    path: str,
    max_members: int = MAX_AHC_MEMBERS,
) -> SplitResult:
    """Split ``ids`` into up to ``branching`` children by embedding similarity."""
    unique = sorted(set(ids))
    placed = [crop_id for crop_id in unique if crop_id in embeddings]
    unplaced = [crop_id for crop_id in unique if crop_id not in embeddings]
    vectors = [embeddings[crop_id] for crop_id in placed]
    method: Literal['ahc', 'kmeans'] = 'kmeans' if len(placed) > max_members else 'ahc'
    groups: dict[Any, list[str]] = {}
    if len(placed) >= max(MIN_SPLIT_MEMBERS, branching):
        if method == 'kmeans':
            groups = await _kmeans_groups(
                placed, vectors, branching=branching, seed=seed, path=path
            )
        else:
            groups = await _ahc_groups(placed, vectors, branching=branching)
    children = sorted((sorted(group) for group in groups.values() if group), key=lambda c: c[0])
    return SplitResult(
        children=children if len(children) >= 2 else [], unplaced=unplaced, method=method
    )


__all__ = ['SplitResult', 'fetch_embeddings', 'split_node']

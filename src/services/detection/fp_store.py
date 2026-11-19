"""Persisted region false-positive centroids.

A small FAISS ``IndexFlatL2`` over per-sub-type false-positive
centroids, plus a metadata sidecar, kept as two objects of the storage layer
(``projects/<slug>/<prefix>_fp/centroids.faiss`` and ``metadata.json``). The index is
serialised with ``faiss.serialize_index`` and written atomically by the store, so a half-written
index is never loadable and no code here builds a path. Both the API process and any background
worker read/write the same store, so it stays consistent across uvicorn workers.

The area name is derived from :class:`~src.config.RegionFields.prefix` (default ``region`` ->
``region_fp``) rather than hardcoded — see ``docs/design/curation_design_rationale.md`` §4.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients.storage.roots import build_rooted_store
from src.config import RegionFields, get_region_fields
from src.config.project_context import current_project
from src.config.storage import storage_root_paths
from src.core.logging import get_logger
from src.domain.storage_keys import make_key


if TYPE_CHECKING:
    from src.clients.storage.roots import RootedStore

logger = get_logger(__name__)

INDEX_NAME = 'centroids.faiss'
METADATA_NAME = 'metadata.json'


def fp_store_area(fields: RegionFields | None = None) -> str:
    """The store key area of the bound project's centroids: ``{fields.prefix}_fp``."""
    return f'{(fields or get_region_fields()).prefix}_fp'


class FalsePositiveCentroidStore:
    """FAISS-backed store of false-positive sub-type centroids of the bound project.

    The store and the region fields can be injected; by default the deployment's storage roots
    and the module-level :class:`RegionFields` are used.
    """

    def __init__(
        self, *, fields: RegionFields | None = None, store: RootedStore | None = None
    ) -> None:
        self._area = fp_store_area(fields)
        self._store = store if store is not None else build_rooted_store(storage_root_paths())
        self._index: Any = None
        self.metadata: dict[str, Any] = {}

    def _key(self, name: str) -> str:
        return make_key('projects', current_project().record.slug, self._area, name)

    def exists(self) -> bool:
        return self._store.exists(self._key(INDEX_NAME))

    def load(self) -> bool:
        """Load the index + metadata from the store. Returns False if not built yet."""
        import faiss

        key = self._key(INDEX_NAME)
        if not self._store.exists(key):
            return False
        with self._store.open_read(key) as handle:
            self._index = faiss.deserialize_index(np.frombuffer(handle.read(), dtype=np.uint8))
        try:
            with self._store.open_read(self._key(METADATA_NAME)) as handle:
                self.metadata = json.loads(handle.read())
        except FileNotFoundError:
            self.metadata = {}
        return True

    def save(self, centroids: np.ndarray, metadata: dict[str, Any]) -> None:
        """Persist ``centroids`` (K x dim) + ``metadata``, each object atomically."""
        import faiss

        index = faiss.IndexFlatL2(int(centroids.shape[1]))
        index.add(np.ascontiguousarray(centroids, dtype=np.float32))
        self._store.write_atomic(self._key(INDEX_NAME), faiss.serialize_index(index).tobytes())
        self._store.write_atomic(self._key(METADATA_NAME), json.dumps(metadata).encode('utf-8'))
        self._index = index
        self.metadata = metadata

    def search(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(distances, subtype_indices)`` to the nearest FP centroid.

        ``faiss.IndexFlatL2`` returns *squared* L2 distance, not L2.
        Every caller (auto-assign FP threshold, suspected-FP threshold,
        the "L2 on unit-norm" comments at the call sites) was written
        assuming plain L2, where orthogonal unit vectors are ``sqrt(2)``
        and identical vectors are 0. Left squared, a distance of 0.20
        (documented as an ~0.90 cosine cut) is actually an ~0.90 *squared*
        distance -> cosine similarity 1 - 0.20/2 = 0.90, which happened to
        read right by coincidence at small values but diverges badly
        everywhere else (e.g. the 0.35 suspected-FP threshold was really
        cosine >= 0.825, not the documented ~0.94). Taking the square root
        here makes every downstream threshold comparison correct in L2
        units without touching the call sites' math.
        """
        x = np.ascontiguousarray(embeddings, dtype=np.float32)
        dist, idx = self._index.search(x, 1)
        return np.sqrt(np.maximum(dist.reshape(-1), 0.0)), idx.reshape(-1)


__all__ = ['FalsePositiveCentroidStore', 'fp_store_area']

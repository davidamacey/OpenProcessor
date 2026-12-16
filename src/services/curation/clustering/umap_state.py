"""Persistence of the fitted UMAP reducer (visualization only).

The fitted reducer is a blob behind the storage seam, key ``projects/<slug>/umap/<state_id>.bin``.
"""

from __future__ import annotations

import io
from typing import Any

from src.clients.storage.roots import RootedStore, build_rooted_store
from src.config.project_context import current_project
from src.config.storage import storage_root_paths
from src.domain.storage_keys import make_key


def reducer_key(state_id: str) -> str:
    return make_key('projects', current_project().record.slug, 'umap', f'{state_id}.bin')


def _store() -> RootedStore:
    return build_rooted_store(storage_root_paths())


def serialize_reducer(reducer: Any) -> bytes:
    import joblib

    buf = io.BytesIO()
    joblib.dump(reducer, buf)
    return buf.getvalue()


def save_reducer(reducer: Any, *, state_id: str) -> str:
    """Write the reducer blob and return its storage key."""
    key = reducer_key(state_id)
    _store().write_atomic(key, serialize_reducer(reducer))
    return key


def reducer_stored(*, state_id: str) -> str | None:
    """The storage key of the reducer when one is stored, else ``None``."""
    key = reducer_key(state_id)
    return key if _store().exists(key) else None

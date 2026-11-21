"""Residual-pool embedding fetch for the item scorers and the UMAP views.

Reads the vectors of the residual pool (items with no confident class, see
:func:`src.db.queries.cluster_pool.residual_pool_where`) from the project's primary item space
through the vector stream, L2-normalized, sorted by wire id. One read, :func:`fetch_residual_embeddings`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.services.curation.clustering.pool_snapshot import snapshot_items


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    matrix /= norms
    return matrix


async def fetch_residual_embeddings(
    session: AsyncSession, project_id: uuid.UUID, *, exclude_holdout: bool = False
) -> tuple[list[str], np.ndarray]:
    """The residual pool as ``(item wire ids, unit rows)``, sorted by id; the session is inside
    ``project_tx``. ``exclude_holdout`` keeps the frozen test holdout out (every scorer and view
    that sits next to training asks for it)."""
    ids, matrix = await snapshot_items(session, project_id, exclude_holdout=exclude_holdout)
    if not ids:
        return [], np.zeros((0, 0), dtype=np.float32)
    return ids, _normalize_rows(matrix)

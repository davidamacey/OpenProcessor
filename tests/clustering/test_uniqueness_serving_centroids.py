"""The uniqueness scorer takes its coarse quantizer from the serving item partition."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pytest
from _config_fixtures import make_project
from test_incremental_bands import SPACE, _data, forget_prototypes

from src.config.project_context import current_project
from src.db.session import async_session_factory, project_tx
from src.services.clustering.activation import activate
from src.services.clustering.run import run_partition
from src.services.curation.item_scores.uniqueness import UniquenessScorer


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


async def _serve(project: uuid.UUID) -> Any:
    """A serving item partition of four clusters (ivf) for ``project``."""
    keys, vectors, centers = _data()
    async with async_session_factory()() as session, project_tx(session, project):
        outcome = await run_partition(
            session,
            project=project,
            target='item',
            level='class',
            space=SPACE,
            method='ivf',
            params={'n_clusters': 4, 'nredo': 5},
            keys=keys,
            vectors=vectors,
            bands=None,
        )
        await activate(
            session,
            project=project,
            partition_id=outcome.partition_id,
            expected_serving=None,
            expected_revision=None,
            by='test',
        )
    return centers


def _bind(monkeypatch: pytest.MonkeyPatch, project: uuid.UUID, slug: str) -> None:
    monkeypatch.setattr(current_project().record, 'id', project, raising=False)
    monkeypatch.setattr(current_project().record, 'slug', slug, raising=False)


async def test_the_scorer_reads_the_serving_partitions_prototypes(
    pg_env, pg, bound_async_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    forget_prototypes()
    slug = f'uq-{uuid.uuid4().hex[:10]}'
    project = make_project(pg, slug)
    _bind(monkeypatch, project, slug)
    await _serve(project)
    centroids = await UniquenessScorer()._load_centroids()
    assert centroids.shape[0] == 4  # the four clusters of the served partition
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-5)


async def test_a_project_with_no_serving_partition_refuses_the_scorer(
    pg_env, pg, bound_async_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    forget_prototypes()
    slug = f'uq-{uuid.uuid4().hex[:10]}'
    _bind(monkeypatch, make_project(pg, slug), slug)
    with pytest.raises(RuntimeError, match='serving item partition'):
        await UniquenessScorer()._load_centroids()

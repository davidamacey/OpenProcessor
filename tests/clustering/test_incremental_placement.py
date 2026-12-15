"""A new item is placed in the cluster of the serving partition's nearest prototype."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from _config_fixtures import make_project

from src.db.session import async_session_factory, project_tx
from src.services.clustering.activation import activate
from src.services.clustering.assign import forget_prototypes, place_new
from src.services.clustering.partitions import PartitionSpace
from src.services.clustering.run import run_partition


pytestmark = [pytest.mark.db, pytest.mark.asyncio]
SPACE = PartitionSpace('pe_embedding', 'pe_core@v1', 'pe_core_v1')


def _data():
    rng = np.random.default_rng(5)
    centers = np.eye(16)[:4] * 5.0
    vectors = np.vstack([c + rng.normal(size=(40, 16)) * 0.1 for c in centers]).astype(np.float32)
    return [i + 1 for i in range(len(vectors))], vectors, centers.astype(np.float32)


@pytest.fixture
def project(pg) -> uuid.UUID:
    return make_project(pg, f'ib-{uuid.uuid4().hex[:10]}')


async def _serving(project):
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


async def test_every_new_item_joins_the_cluster_of_its_nearest_prototype(pg_env, project) -> None:
    forget_prototypes()
    centers = await _serving(project)
    near = centers[:2] + 0.05
    async with async_session_factory()() as session, project_tx(session, project):
        placed = await place_new(
            session,
            project=project,
            target='item',
            item_ids=['n0', 'n1', 'far'],
            vectors=np.vstack([near, np.ones(16, dtype=np.float32)]),
        )
    assert [p.state for p in placed] == ['assigned'] * 3
    assert placed[0].cluster_uid != placed[1].cluster_uid
    assert placed[0].assigned_by == 'incremental'


async def test_a_project_with_no_serving_partition_places_nothing(pg_env, project) -> None:
    forget_prototypes()
    async with async_session_factory()() as session, project_tx(session, project):
        assert (
            await place_new(
                session,
                project=project,
                target='item',
                item_ids=['x'],
                vectors=np.ones((1, 16), dtype=np.float32),
            )
            == []
        )

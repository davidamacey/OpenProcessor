"""P3: ``GET {prefix}/stats``."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from _class_registry_fake import registry_of

from src.config.project_context import bind_project
from src.services.projects import lifecycle
from src.services.projects.registry import ProjectRegistry, set_project_registry
from src.services.projects.stats import project_stats

from . import _promoted_seed as promoted_seed
from .conftest import FakeLifecycleOpenSearch, fake_ensure_indexes


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('projects_state_env', 'pg_registry')]


@pytest.fixture(autouse=True)
def _noop_ensure_indexes():
    with patch(
        'src.services.curation.index_bootstrap.ensure_indexes',
        new=AsyncMock(side_effect=fake_ensure_indexes),
    ):
        yield


def _seed_summaries(pg, record, *, items: int, holdout: int = 0, pending: int = 0) -> None:
    """The summary rows the write path leaves for ``items`` items (``holdout`` of them held out)."""
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for held, n in ((False, items - holdout), (True, holdout)):
            conn.execute(
                'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
                "class_validated, excluded, holdout, n) VALUES (%s, 'camera', 0, '', '', false, "
                'false, %s, %s)',
                (record.id, held, n),
            )
        conn.execute(
            "INSERT INTO sum_photos (project_id, source, located, n) VALUES (%s, 'camera', false, %s)",
            (record.id, items),
        )
        conn.execute(
            'INSERT INTO sum_region (project_id, class_id, region_status, region_validated, '
            "region_verifier, n) VALUES (%s, 0, 'pending_detection', false, '', %s)",
            (record.id, pending),
        )


async def _stats(record) -> dict:
    from src.db.session import async_session_factory

    with bind_project(record):
        async with async_session_factory()() as session:
            return await project_stats(session)


def test_project_stats_counts_and_disk(pg) -> None:
    client = FakeLifecycleOpenSearch()
    registry = ProjectRegistry()
    set_project_registry(registry)
    asyncio.run(lifecycle.create_project(client, slug='cars', display_name='Cars'))
    asyncio.run(lifecycle.create_project(client, slug='dogs', display_name='Dogs'))
    asyncio.run(registry.ensure_fresh())
    asyncio.run(promoted_seed.seed())
    record = registry.get('cars')
    assert record is not None

    _seed_summaries(pg, record, items=2, pending=1)
    stats = asyncio.run(_stats(record))

    assert stats['counts']['items'] == 2
    assert stats['counts']['images'] == 2
    assert stats['counts']['pending_detection'] == 1
    assert stats['counts']['items_embedded'] == 0  # a primary item space, no vectors yet
    assert 'disk' in stats
    assert stats['jobs']['running'] == []
    assert any(entry['name'] for entry in stats['indexes'])


def test_project_stats_reads_real_holdout_models_and_class_registry(
    pg, tmp_path, monkeypatch
) -> None:
    models = tmp_path / 'models'
    for name, owner in (
        ('cars__det_v1', 'cars'),
        ('dogs__det_v1', 'dogs'),
        ('cars__det_v2', 'cars'),
    ):
        (models / name).mkdir(parents=True)
        promoted_seed.stage(name, project=owner)
    monkeypatch.setattr(
        'src.services.training.triton_repo.resolve_triton_models_dir', lambda: models
    )

    client = FakeLifecycleOpenSearch()
    registry = ProjectRegistry()
    set_project_registry(registry)
    asyncio.run(lifecycle.create_project(client, slug='cars', display_name='Cars'))
    asyncio.run(lifecycle.create_project(client, slug='dogs', display_name='Dogs'))
    asyncio.run(promoted_seed.seed())
    asyncio.run(registry.ensure_fresh())
    record = registry.get('cars')
    assert record is not None
    registry_of(record).seed(['car', 'truck', 'van'])

    _seed_summaries(pg, record, items=3, holdout=2)
    counts = asyncio.run(_stats(record))['counts']

    assert counts['holdout_items'] == 2
    assert counts['promoted_models'] == 2
    assert counts['classes'] == 3

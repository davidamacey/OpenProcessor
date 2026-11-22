"""``scripts/opensearch/migrate.py`` creates what is missing and, run again, issues no write
(2F-4): ``db-migrate`` runs on every start of the stack. It creates the deployment-wide indexes
only; no project owns a search index. The default project is bootstrapped before it."""

from __future__ import annotations

import pytest

from scripts.db import migrate as db_migrate
from scripts.opensearch import migrate as opensearch_migrate
from tests.opensearch.fake_cluster import FakeCluster, FakeGlobalClient


@pytest.mark.asyncio
async def test_a_fresh_run_creates_the_global_indexes_and_no_project_index(
    cluster: FakeCluster, global_client: FakeGlobalClient
) -> None:
    report = await opensearch_migrate.migrate(global_client)  # type: ignore[arg-type]

    assert set(report.global_indexes) == set(FakeGlobalClient.NAMES)
    assert set(cluster.indexes) == set(FakeGlobalClient.NAMES)
    assert not [name for name in cluster.indexes if name.startswith('op_prj_')]


@pytest.mark.asyncio
async def test_a_second_run_issues_no_write(
    cluster: FakeCluster, global_client: FakeGlobalClient
) -> None:
    await opensearch_migrate.migrate(global_client)  # type: ignore[arg-type]
    assert cluster.writes
    cluster.writes.clear()

    await opensearch_migrate.migrate(global_client)  # type: ignore[arg-type]

    assert cluster.writes == []


@pytest.mark.asyncio
async def test_an_index_that_cannot_be_created_fails_the_step(
    global_client: FakeGlobalClient,
) -> None:
    async def refuse(force_recreate: bool = False) -> dict[str, bool]:
        return {'visual_search_global': True, 'visual_search_vehicles': False}

    global_client.create_all_indexes = refuse  # type: ignore[method-assign]

    with pytest.raises(opensearch_migrate.IndexMigrationError, match='visual_search_vehicles'):
        await opensearch_migrate.migrate(global_client)  # type: ignore[arg-type]


def test_the_default_project_is_bootstrapped_before_the_indexes_are_migrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def bootstrap_default_project() -> None:
        order.append('bootstrap_default_project')

    async def opensearch_run() -> None:
        order.append('opensearch_run')

    async def run_with_engine(coro, _name: str, *, one_shot: bool) -> None:
        assert one_shot
        await coro

    monkeypatch.setattr(db_migrate, 'sync_embedding_catalog', lambda: order.append('catalog'))
    monkeypatch.setattr(db_migrate, 'seed_builtin_models', lambda: order.append('engines'))
    monkeypatch.setattr(db_migrate, 'bootstrap_default_project', bootstrap_default_project)
    monkeypatch.setattr(db_migrate, 'opensearch_run', opensearch_run)
    monkeypatch.setattr(db_migrate, 'run_with_engine', run_with_engine)

    db_migrate.post_upgrade()

    assert order == ['catalog', 'engines', 'bootstrap_default_project', 'opensearch_run']

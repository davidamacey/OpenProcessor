"""``db verify`` and the class reconciliation, driven by an in-memory reader (no search service)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from fixtures.job_rows import make_project, sql

from src.clients.storage.local import LocalFsStore
from src.db.session import async_session_factory, deployment_tx
from src.services.upgrade.class_reconcile import reconcile_classes
from src.services.upgrade.db_verify import verify_database


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fixtures.postgres import PgDatabase

    from src.services.upgrade.from_060.admin_client import ControlReader

REGISTRY = {0: 'car', 1: 'traffic_light'}


class FakeReader:
    """The methods of ``ControlReader`` that ``db verify`` calls, answering from in-memory documents."""

    def __init__(self, indexes: dict[str, dict[str, dict[str, Any]]]) -> None:
        self.indexes = indexes

    async def index_exists(self, name: str) -> bool:
        return name in self.indexes

    async def get_field(self, name: str, ids: list[str], field: str) -> dict[str, Any]:
        return {i: self.indexes[name][i].get(field) for i in ids if i in self.indexes[name]}

    async def iter_docs(self, name: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        for doc_id, source in self.indexes[name].items():
            yield doc_id, source


CLEAN: dict[str, dict[str, Any]] = {
    'a': {'class_id': 0, 'class_name': 'car'},
    'b': {'class_id': 1, 'class_name': 'Traffic Light'},
    'c': {'detected': True},
}
DRIFTED: dict[str, dict[str, Any]] = {
    **CLEAN,
    'd': {'class_id': 99, 'class_name': 'bus'},
    'e': {'class_id': 0, 'class_name': 'truck'},
}


def _reader(indexes: dict[str, dict[str, dict[str, Any]]]) -> ControlReader:
    return cast('ControlReader', FakeReader(indexes))


@pytest.mark.asyncio
async def test_reconcile_reports_an_unknown_class_id_and_a_disagreeing_name() -> None:
    drift = await reconcile_classes(_reader({'items': DRIFTED}), 'items', REGISTRY)
    assert (drift.items, drift.unknown_class_id, drift.name_disagrees) == (5, 1, 1)
    assert {s['kind'] for s in drift.samples} == {'unknown_class_id', 'name_disagrees'}


@pytest.mark.asyncio
async def test_reconcile_reports_nothing_for_a_clean_set() -> None:
    drift = await reconcile_classes(_reader({'items': CLEAN}), 'items', REGISTRY)
    assert drift.clean
    assert (drift.items, drift.samples) == (3, [])


@pytest.mark.db
@pytest.mark.asyncio
async def test_verify_database_reports_drift_and_a_missing_stored_file(
    pg_env: PgDatabase, bound_async_engine, tmp_path: Path
) -> None:
    project = make_project(pg_env, 'verifyp')
    sql(pg_env, 'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 2)', project)
    for class_id, name in REGISTRY.items():
        sql(
            pg_env,
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            'VALUES (%s, %s, %s, %s)',
            project,
            class_id,
            name,
            name,
        )
    sql(
        pg_env,
        'INSERT INTO models (project_id, name, version, origin, family, task, labels, '
        "artifact_storage_key, created_by) VALUES (%s, 'm', 1, 'uploaded', 'yolo', 'detect', "
        "ARRAY['car'], 'models/verifyp__m/1/model.plan', 'test')",
        project,
    )
    index_names = dict(
        sql(pg_env, 'SELECT role, index_name FROM project_indexes WHERE project_id = %s', project)
    )
    indexes: dict[str, dict[str, dict[str, Any]]] = {n: {} for n in index_names.values()}
    indexes[index_names['items']] = DRIFTED
    store = LocalFsStore(tmp_path)
    async with async_session_factory()() as session, deployment_tx(session, 'test db verify'):
        report = await verify_database(session, _reader(indexes), store)
    assert not report.clean
    assert report.missing_indexes == []
    assert report.class_drift['verifyp']['unknown_class_id'] == 1
    assert report.class_drift['verifyp']['name_disagrees'] == 1
    assert [m['key'] for m in report.missing_storage] == ['models/verifyp__m/1/model.plan']

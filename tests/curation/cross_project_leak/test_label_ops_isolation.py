"""Label operations belong to the project that made them: its list, its rows, its undo."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

from curation.cross_project_leak._constants import SCOPED


if TYPE_CHECKING:
    from curation.cross_project_leak._transport import LeakEnv


pytestmark = pytest.mark.db


def _stored_op_ids(leak_env: LeakEnv, slug: str) -> list[str]:
    """The ids of the ``label_operations`` rows the database holds for ``slug``."""
    import asyncio

    from src.db.repos.records import list_label_operations
    from src.db.session import async_session_factory, project_tx

    project_id = leak_env.records[slug].id

    async def read() -> list[str]:
        async with async_session_factory()() as session, project_tx(session, project_id):
            rows = await list_label_operations(session, project_id, limit=100)
        return [str(r.id) for r in rows]

    return asyncio.run(read())


def _record_op(leak_env: LeakEnv, slug: str) -> str:
    """A written label operation in ``slug``, made as the write routes make it (the record first,
    then the status ``written``); no item is needed to test who owns the record."""
    import asyncio

    from src.config.project_context import bind_project
    from src.db.repos.records import new_label_operation_id
    from src.db.session import async_session_factory, project_tx
    from src.services.curation.label_ops import store

    new = store.NewLabelOp(
        kind='label',
        writer='human:label_crop',
        class_name='car',
        class_id=1,
        target='crop_ids',
        selected=1,
    )

    async def make() -> str:
        project_id = leak_env.records[slug].id
        async with async_session_factory()() as session, project_tx(session, project_id):
            op_id = await new_label_operation_id(session)
            record = await store.create_op_in(session, new, op_id, None)
        record.status = 'written'
        record.count = 1
        await store.save_op(record)
        return record.op_id

    with bind_project(leak_env.records[slug]):
        return asyncio.run(make())


def test_an_operation_is_listed_and_stored_only_in_its_own_project(leak_env: LeakEnv) -> None:
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    op_id = _record_op(leak_env, 'alpha')

    def listed(slug: str) -> list[str]:
        resp = client.get(f'{SCOPED.format(project=slug)}/label_ops')
        assert resp.status_code == 200, resp.text
        return [o['op_id'] for o in resp.json()['items']]

    assert listed('alpha') == [op_id]
    assert listed('beta') == []
    assert listed('default') == []
    assert _stored_op_ids(leak_env, 'alpha') == [op_id]
    for slug in ('beta', 'default'):
        assert _stored_op_ids(leak_env, slug) == [], 'the row exists only under the owning project'


def test_listing_reads_no_search_index(leak_env: LeakEnv) -> None:
    """The counts come from the record, so listing touches no index, of any project."""
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    _record_op(leak_env, 'alpha')
    leak_env.accesses.clear()

    resp = client.get(f'{SCOPED.format(project="alpha")}/label_ops')

    assert resp.status_code == 200, resp.text
    assert len(resp.json()['items']) == 1
    touched = {idx for _b, _m, _u, idx in leak_env.accesses if idx} - {'op_global_configs'}
    assert touched == set(), f'the list reached search indexes: {touched}'


def test_another_projects_operation_id_is_404_and_nothing_changes(leak_env: LeakEnv) -> None:
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    op_id = _record_op(leak_env, 'alpha')

    for dry_run in (True, False):
        resp = client.post(
            f'{SCOPED.format(project="beta")}/label_ops/{op_id}/undo', json={'dry_run': dry_run}
        )
        assert resp.status_code == 404, resp.text
        assert resp.json()['detail']['error'] == 'label_op_not_found'

    alpha = client.get(f'{SCOPED.format(project="alpha")}/label_ops').json()['items']
    assert [(o['op_id'], o['status']) for o in alpha] == [(op_id, 'written')], 'still written'
    # Alpha can still undo its own operation.
    dry = client.post(
        f'{SCOPED.format(project="alpha")}/label_ops/{op_id}/undo', json={'dry_run': True}
    )
    assert dry.status_code == 200, dry.text

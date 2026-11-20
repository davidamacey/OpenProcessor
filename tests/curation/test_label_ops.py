"""A single label write (``PUT /crops/{id}/label``) is recorded as a label operation: the same
record and undo as a bulk label, written in the request with no job behind it. The writes and the
undo against real rows are in ``tests/db/test_label_writes.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from _class_registry_fake import use_registry

from curation.query_fakes import QueryFakeOpenSearch


if TYPE_CHECKING:
    import pytest
    from _class_registry_fake import InMemoryRegistry

BASE = '/curation/projects/default'


def test_the_route_records_one_op_for_one_crop(
    client_for: Any,
    registry: InMemoryRegistry,
    ids: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No database: the route hands one id to the recorded write with the single-write record
    (kind, writer, one selected id, no owning job) and answers its ``op_id``."""
    from curation.seen_fakes import seen
    from src.routers.curation import crops_write

    use_registry(registry)
    calls: list[dict[str, Any]] = []

    async def recorded(crop_ids: list[str], **kw: Any) -> dict[str, Any]:
        calls.append({'ids': crop_ids, **kw})
        return {'updated': 1, 'updated_ids': crop_ids, 'op_id': 'op-fixed'}

    monkeypatch.setattr(crops_write, 'write_recorded', recorded)
    resp = client_for(QueryFakeOpenSearch({})).put(
        f'{BASE}/crops/c1/label', json={'class_id': ids['widget']}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        'crop_id': 'c1',
        'class_id': ids['widget'],
        'class_name': 'widget',
        'op_id': 'op-fixed',
    }
    (call,) = calls
    assert call['ids'] == ['c1']
    assert call['job_id'] is None
    op = call['op']
    assert (op.kind, op.writer, op.class_name, op.target, op.selected) == (
        'label',
        'human:label_crop',
        'widget',
        'crop_ids',
        1,
    )
    build = asyncio.run(call['build_for'](None, 'op-fixed'))
    [draft] = build(seen()).claims
    assert (draft.op_id, draft.payload.class_name) == ('op-fixed', 'widget')


def test_an_unknown_crop_is_404(
    client_for: Any,
    registry: InMemoryRegistry,
    ids: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation import crops_write

    use_registry(registry)

    async def nothing_written(crop_ids: list[str], **_kw: Any) -> dict[str, Any]:
        return {'updated': 0, 'updated_ids': [], 'op_id': 'op-fixed'}

    monkeypatch.setattr(crops_write, 'write_recorded', nothing_written)
    resp = client_for(QueryFakeOpenSearch({})).put(
        f'{BASE}/crops/none/label', json={'class_id': ids['widget']}
    )
    assert resp.status_code == 404, resp.text

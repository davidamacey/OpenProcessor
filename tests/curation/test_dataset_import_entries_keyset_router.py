"""``GET {P}/datasets/imports/{import_id}/entries`` pages by keyset: a cursor in, ``next_cursor`` out,
every ledger row seen once, ``total`` counted once and carried. The SQL is covered by
``tests/db/test_dataset_import_entries_plans.py`` (pending the wave run); fakes of the two reads stand
in for it here."""

from __future__ import annotations

import contextlib
import types
import uuid
from typing import TYPE_CHECKING, Any

from _curation_app import shared_curation_app
from fastapi.testclient import TestClient

from src.db.repos import dataset_import_rows as repo
from src.routers.curation import datasets
from src.services.curation.dataset_import import control, rows


if TYPE_CHECKING:
    import pytest


IMPORT = uuid.UUID(int=3)
URL = f'/curation/projects/default/datasets/imports/{IMPORT}/entries'
KEYS = [f'img/{n}.jpg' for n in range(5)]


def _client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, list[str]]:
    counts: list[str] = []

    @contextlib.asynccontextmanager
    async def sessions() -> Any:
        yield None

    async def entry_rows(
        _session: Any, _import_id: Any, _filters: Any, *, after: Any, limit: int
    ) -> list[dict[str, Any]]:
        found = [k for k in KEYS if after is None or k > after[0]][:limit]
        return [
            {
                'k0': k,
                'image_key': k,
                'status': 'written',
                'photo_key': 1,
                'error': None,
                'detail': {'source_stem': k},
            }
            for k in found
        ]

    async def entry_total(_session: Any, _import_id: Any, _filters: Any) -> int:
        counts.append('count')
        return len(KEYS)

    async def open_import(_import_id: str) -> Any:
        return types.SimpleNamespace(import_id=str(IMPORT))

    monkeypatch.setattr(repo, 'entry_rows', entry_rows)
    monkeypatch.setattr(repo, 'entry_total', entry_total)
    monkeypatch.setattr(control, 'ledger_of', lambda view: rows.Ledger(sessions, view.import_id))
    monkeypatch.setattr(datasets, '_open', open_import)
    return TestClient(shared_curation_app(datasets.router)), counts


def test_pages_by_cursor_see_every_entry_once_and_count_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, counts = _client(monkeypatch)
    seen: list[str] = []
    params: dict[str, str | int] = {'page_size': 2}
    pages = 0
    while True:
        body = client.get(URL, params=params).json()
        pages += 1
        seen += [e['rel_path'] for e in body['items']]
        assert body['total'] == len(KEYS)
        assert 'page' not in body
        if body['next_cursor'] is None:
            break
        params = {'page_size': 2, 'cursor': body['next_cursor']}
    assert pages == 3
    assert seen == KEYS
    assert counts == ['count']


def test_a_foreign_cursor_is_400(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = _client(monkeypatch)[0].get(URL, params={'cursor': 'garbage'})
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'cursor_invalid'

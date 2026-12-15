"""The failed objects of an ingest source are served a page at a time by keyset, never OFFSET.

The statement is compiled and read (its rows are checked on PostgreSQL in
``test_ingest_source_files_claim.py``, its plan in ``tests/db/test_ingest_source_errors_plans.py``); the
service cuts and mints the cursor; the route serves the page and refuses a cursor it did not serve.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

from src.db.repos.ingest_sources import errors_statement
from src.services.curation.bulk_ingest import source_runs
from src.services.curation.bulk_ingest.sources import IngestSource
from src.services.curation.list_cursor import CursorError, encode_cursor
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import Callable

T0 = dt.datetime(2026, 12, 4, 12, 0, tzinfo=dt.UTC)


def _rows(n: int) -> list[dict[str, Any]]:
    """Newest first; ties on the time are by key."""
    return [
        {
            'key': f'f{i:03}\x1fv1',
            'state': 'failed',
            'attempts': 1,
            'error': 'broke',
            'at': T0 - dt.timedelta(seconds=i // 2),
        }
        for i in range(n)
    ]


class _Queue:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def errors(self, *, limit: int, after: tuple[dt.datetime, str] | None) -> list[dict[str, Any]]:
        rows = self.rows
        if after is not None:
            rows = [
                r
                for r in rows
                if (-r['at'].timestamp(), r['key']) > (-after[0].timestamp(), after[1])
            ]
        return rows[:limit]


@pytest.fixture
def queue(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], _Queue]:
    def make(n: int) -> _Queue:
        q = _Queue(_rows(n))
        monkeypatch.setattr(source_runs, 'source_queue', lambda _source: q)
        return q

    return make


def test_the_statement_resumes_by_the_last_row_and_has_no_offset() -> None:
    first = str(errors_statement(uuid.uuid4(), None, 21).compile(dialect=postgresql.dialect()))
    later = str(errors_statement(uuid.uuid4(), (T0, 'k'), 21).compile(dialect=postgresql.dialect()))
    assert 'OFFSET' not in first.upper()
    assert 'OFFSET' not in later.upper()
    assert 'updated_at <' in later
    assert 'updated_at <' not in first
    assert 'ORDER BY ingest_source_files.updated_at DESC, ingest_source_files.file_key' in later


def test_walking_the_pages_serves_every_failure_once(queue: Callable[[int], _Queue]) -> None:
    queue(45)
    seen: list[str] = []
    sizes: list[int] = []
    cursor = None
    while True:
        page, cursor = source_runs.error_page(fake_as(IngestSource, object()), cursor, 20)
        sizes.append(len(page))
        seen += [e['key'] for e in page]
        if cursor is None:
            break
    assert sizes == [20, 20, 5]
    assert seen == [f'f{i:03}' for i in range(45)]
    assert len(set(seen)) == 45


def test_a_list_of_exactly_one_page_has_no_next_cursor(queue: Callable[[int], _Queue]) -> None:
    queue(20)
    page, cursor = source_runs.error_page(fake_as(IngestSource, object()), None, 20)
    assert (len(page), cursor) == (20, None)


@pytest.mark.parametrize(
    'cursor',
    [
        'not-a-cursor',
        encode_cursor('another_list', ['2026-12-04T12:00:00+00:00', 'k']),
        encode_cursor(source_runs.ERRORS_SORT, ['x']),
    ],
)
def test_a_cursor_this_list_did_not_serve_is_refused(
    queue: Callable[[int], _Queue], cursor: str
) -> None:
    queue(3)
    with pytest.raises(CursorError):
        source_runs.error_page(fake_as(IngestSource, object()), cursor, 20)


def test_the_route_serves_a_page_and_refuses_a_foreign_cursor(
    queue: Callable[[int], _Queue], monkeypatch: pytest.MonkeyPatch
) -> None:
    from _curation_app import mount_curation_routers

    from src.routers.curation import ingest_sources, router as curation_router

    queue(30)

    async def load(_source_id: str) -> object:
        return object()

    monkeypatch.setattr(ingest_sources, '_load', load)
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    client = TestClient(app)
    base = '/curation/projects/default/ingest/sources/s1/errors'
    first = client.get(base, params={'limit': 10})
    assert first.status_code == 200, first.text
    body = first.json()
    assert [e['key'] for e in body['errors']] == [f'f{i:03}' for i in range(10)]
    assert body['next_cursor']
    second = client.get(base, params={'limit': 10, 'cursor': body['next_cursor']}).json()
    assert second['errors'][0]['key'] == 'f010'
    assert client.get(base, params={'cursor': 'nope'}).status_code == 400

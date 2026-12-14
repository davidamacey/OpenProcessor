"""The erasure counts a phone's accepted upload as a reference to its original (plan
``docs/design/phone_async_ingest_plan.md`` section 5.3).

The hook that ends a phone's upload keeps the bytes under their content key and writes a ``phone_uploads`` row; the
job stores the photo later. Until then no photo names the bytes, so the count that decides whether an original may be
removed (``files._remove_originals``, under the original's advisory lock) must see the row, or an erase of a photo with
the same bytes would remove an object a queued upload is about to name. The recorder takes the same lock before it
writes its row, so a row is either counted here or its writer waits, finds the object gone and keeps it again.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos import erasure


def _sql() -> str:
    return ' '.join(str(erasure._ROWS_NAMING_ORIGINAL).split())


def test_the_count_adds_the_live_uploads_that_name_the_original() -> None:
    sql = _sql()
    assert 'FROM phone_uploads' in sql
    assert "state IN ('queued', 'waiting', 'processing')" in sql
    assert 'u.content_sha256 = w.sha' in sql


def test_a_refused_upload_is_not_a_reference_and_the_count_stays_inside_the_project() -> None:
    sql = _sql()
    uploads = sql[sql.index('FROM phone_uploads') :]
    assert "'failed'" not in uploads
    assert 'project_id = :p' in uploads


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Row:
    def __init__(self, sha: str, n: int) -> None:
        self.sha, self.n = sha, n


@pytest.mark.asyncio
async def test_the_count_is_one_statement_for_the_whole_group_and_returns_every_hash() -> None:
    calls: list[dict[str, Any]] = []

    class Session:
        async def execute(self, _statement: Any, params: dict[str, Any]) -> _Rows:
            calls.append(params)
            return _Rows([_Row('a' * 64, 1), _Row('b' * 64, 0)])

    session: Any = Session()
    found = await erasure.count_rows_naming_original(
        session, uuid.uuid4(), ['b' * 64, 'a' * 64, 'a' * 64]
    )
    assert found == {'a' * 64: 1, 'b' * 64: 0}
    assert len(calls) == 1
    assert calls[0]['hexes'] == ['a' * 64, 'b' * 64]
    assert calls[0]['shas'] == [bytes.fromhex('a' * 64), bytes.fromhex('b' * 64)]

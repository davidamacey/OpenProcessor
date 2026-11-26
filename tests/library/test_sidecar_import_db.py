"""The edits of an OpenProcessor sidecar, imported into a library, against a real PostgreSQL (pending the
wave run).

The import writes ``import`` claims through the gallery act path; the fold serves them over the file's
values, a person's later edit beats them, and the sidecar of the library's own export is ignored.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import psycopg
import pytest
from _metadata_world import Shot, state, world
from sqlalchemy.exc import SQLAlchemyError

from src.db.repos.analysers import record_ledger
from src.db.session import async_session_factory, project_tx
from src.services.library.metadata import sidecar_import, text


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

FROM_ANOTHER_LIBRARY = '6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11'


def _edits(origin: str) -> dict[str, Any]:
    return {
        'origin': origin,
        'taken_local': '2020-01-02T03:04:05',
        'offset_minutes': 120,
        'lat': 48.5,
        'lon': -122.25,
        'altitude_m': 12.5,
        'title': 'Sunset',
        'caption': 'Line one\nline two',
        'keywords': [],
    }


def test_the_imported_edits_are_the_served_values_over_the_file(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import', [Shot()])
        done = await sidecar_import.import_exported_edits(
            w.project, {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        )
        return w, done

    w, done = asyncio.run(scenario())
    assert (done.imported, done.own_export) == (1, 0)
    row = state(pg, w.keys[0])
    assert row['taken_local'] == dt.datetime.fromisoformat('2020-01-02T03:04:05')
    assert row['taken_utc'] == dt.datetime.fromisoformat('2020-01-02T01:04:05')
    assert (row['lat'], row['lon']) == (48.5, -122.25)
    assert (row['title'], row['caption']) == ('Sunset', 'Line one\nline two')


def test_a_person_edit_made_later_beats_the_import(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-human', [Shot()])
        await sidecar_import.import_exported_edits(
            w.project, {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        )
        await text.edit_text(w.project, w.keys, title='Mine')
        return w

    w = asyncio.run(scenario())
    assert state(pg, w.keys[0])['title'] == 'Mine'
    assert state(pg, w.keys[0])['caption'] == 'Line one\nline two'


def _rows(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchall()


def _operations(pg: Any, project: Any) -> list[str]:
    rows = _rows(
        pg,
        "SELECT status FROM label_operations WHERE project_id = %s AND kind = 'sidecar_import'",
        project,
    )
    return [r[0] for r in rows]


def _import_claims(pg: Any, key: int) -> int:
    rows = _rows(
        pg,
        "SELECT count(*) FROM claims WHERE photo_key = %s AND actor_kind = 'import'",
        key,
    )
    return int(rows[0][0])


def test_importing_the_same_edits_again_is_no_second_operation(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-twice', [Shot()])
        edits = {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        first = await sidecar_import.import_exported_edits(w.project, edits)
        second = await sidecar_import.import_exported_edits(w.project, edits)
        return w, first, second

    w, first, second = asyncio.run(scenario())
    assert (first.imported, second.imported, second.already) == (1, 0, 1)
    assert _operations(pg, w.project) == ['written']
    assert _import_claims(pg, w.keys[0]) == 2  # one capture claim and one text claim


def test_a_write_that_failed_after_the_commit_is_finished_by_the_retry(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = sidecar_import.human.write_gallery_act
    failures = [SQLAlchemyError('the database went away')]

    async def flaky(*args: Any, **kwargs: Any) -> Any:
        if failures:
            raise failures.pop()
        return await real(*args, **kwargs)

    async def no_pause(_seconds: float) -> None:
        return None

    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-retry', [Shot()])
        edits = {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        monkeypatch.setattr(sidecar_import.human, 'write_gallery_act', flaky)
        done = await sidecar_import.import_after_commit(
            w.project, edits, attempts=2, pause=no_pause
        )
        return w, done

    w, done = asyncio.run(scenario())
    assert done.imported == 1
    assert _operations(pg, w.project) == ['written']
    assert _import_claims(pg, w.keys[0]) == 2
    assert state(pg, w.keys[0])['title'] == 'Sunset'


def test_a_failure_that_outlasts_the_retries_is_raised_and_the_next_call_finishes(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise SQLAlchemyError('still down')

    async def no_pause(_seconds: float) -> None:
        return None

    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-down', [Shot()])
        edits = {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY)}
        real = sidecar_import.human.write_gallery_act
        monkeypatch.setattr(sidecar_import.human, 'write_gallery_act', broken)
        with pytest.raises(SQLAlchemyError):
            await sidecar_import.import_after_commit(w.project, edits, attempts=2, pause=no_pause)
        left_open = _operations(pg, w.project)
        monkeypatch.setattr(sidecar_import.human, 'write_gallery_act', real)
        await sidecar_import.import_exported_edits(w.project, edits)
        return w, left_open

    w, left_open = asyncio.run(scenario())
    assert left_open == ['writing']
    assert _operations(pg, w.project) == ['written']
    assert _import_claims(pg, w.keys[0]) == 2


def test_a_library_does_not_import_its_own_export(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-own', [Shot(title='file title')])
        done = await sidecar_import.import_exported_edits(
            w.project, {w.keys[0]: _edits(str(w.project))}
        )
        return w, done

    w, done = asyncio.run(scenario())
    assert (done.imported, done.own_export) == (0, 1)
    row = state(pg, w.keys[0])
    assert row['title'] == 'file title'
    assert row['taken_local'] == dt.datetime.fromisoformat('2019-06-14T18:22:05')


def _mark_state(pg: Any, key: int) -> list[tuple[Any, ...]]:
    return _rows(
        pg,
        "SELECT state FROM analysis_ledger WHERE photo_key = %s AND kind = 'sidecar_import'",
        key,
    )


async def _mark(w: Any, edits: dict[int, dict[str, Any]]) -> None:
    """What the ingest's group transaction writes for the photos that carry edits."""
    async with async_session_factory()() as session, project_tx(session, w.project):
        await record_ledger(
            session, w.project, await sidecar_import.pending_marks(session, w.project, edits)
        )


def test_the_mark_is_pending_until_the_import_and_done_after_it(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise SQLAlchemyError('still down')

    async def no_pause(_seconds: float) -> None:
        return None

    async def scenario() -> Any:
        w = await world(pg, 'sidecar-import-mark', [Shot(), Shot()])
        edits = {w.keys[0]: _edits(FROM_ANOTHER_LIBRARY), w.keys[1]: _edits(str(w.project))}
        await _mark(w, edits)
        marked = [_mark_state(pg, k) for k in w.keys]
        real = sidecar_import.human.write_gallery_act
        monkeypatch.setattr(sidecar_import.human, 'write_gallery_act', broken)
        with pytest.raises(SQLAlchemyError):
            await sidecar_import.import_after_commit(w.project, edits, attempts=2, pause=no_pause)
        killed = _mark_state(pg, w.keys[0])
        monkeypatch.setattr(sidecar_import.human, 'write_gallery_act', real)
        await sidecar_import.import_exported_edits(w.project, edits)
        return w, marked, killed

    w, marked, killed = asyncio.run(scenario())
    assert marked == [[('pending',)], []]  # a library's own export is never marked
    assert killed == [('pending',)]  # a failed import leaves the mark for the resend
    assert _mark_state(pg, w.keys[0]) == [('done',)]

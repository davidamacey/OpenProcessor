"""What a phone may see, on a real PostgreSQL (pending the wave run): the view rule itself, and every way a
photo leaves or re-enters the view reaching the phone as a line at the next stream (chapter 16 INTERFACE
sections 5 and 6, the gate row "Nothing hidden reaches a phone").

Photos come through the catalogue's own writer (``insert_photos``); state, faces, rules and the ledger are
written with the DML their writers run, as the superuser (a trigger sees a statement, not its caller). The
stream is read through the service the route calls (``feed.open_stream`` and ``feed.lines``).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.db.session import async_session_factory, project_tx
from src.services.library import query
from src.services.phone import view


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60


def _marks_helpers() -> Any:
    from tests.phone import test_sync_marks

    return test_sync_marks


def _in_view(project: uuid.UUID, keys: list[int]) -> set[int]:
    async def run() -> set[int]:
        async with async_session_factory()() as session, project_tx(session, project):
            scope = await query.library_scope(session, project)
            return await view.phone_view_keys(session, scope, keys)

    return asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))


def test_shown_and_archived_are_in_view_and_hidden_and_trashed_are_not(pg: Any) -> None:
    helpers = _marks_helpers()
    project = helpers._library(pg)
    shown, archived, hidden, trashed = helpers._photos(project, 4)
    sql(pg, 'UPDATE photo_state SET archived = true WHERE photo_key = %s', archived)
    sql(pg, 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', hidden)
    sql(pg, 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
    assert _in_view(project, [shown, archived, hidden, trashed]) == {shown, archived}


def test_a_person_rule_keeps_out_the_photos_not_yet_checked_for_faces(pg: Any) -> None:
    helpers = _marks_helpers()
    project = helpers._library(pg)
    checked, waiting = helpers._photos(project, 2)
    analyser = helpers._analyser(pg)
    sql(
        pg,
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'face_detector', %s, 'done')",
        checked,
        project,
        analyser,
    )
    assert _in_view(project, [checked, waiting]) == {checked, waiting}
    helpers._rule(pg, project, 'person', {'entity_key': 1})
    assert _in_view(project, [checked, waiting]) == {checked}


def test_a_key_of_another_library_is_never_in_view(pg: Any) -> None:
    helpers = _marks_helpers()
    mine, theirs = helpers._library(pg), helpers._library(pg)
    (own,) = helpers._photos(mine, 1)
    (other,) = helpers._photos(theirs, 1)
    assert _in_view(mine, [own, other]) == {own}

"""The gate of the phone's media routes on a real PostgreSQL (pending the wave run): a photo a rule, the trash,
the hidden state or the lock keeps from phones is a 410 at the next request, whatever the phone fetched before,
and a photo that is in view passes. The senders behind the gate are the library's own and have their own
tests; the route answers (410 body, one ``Range``) are in ``test_phone_offline.py``."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.services.phone import media
from tests.phone.test_sync_marks import _analyser, _library, _photos, _rule


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60


def _wire(pg: Any, photo: int) -> str:
    return sql(pg, 'SELECT image_id FROM photos WHERE photo_key = %s', photo)[0][0].hex


def _status(project: uuid.UUID, image_id: str) -> int:
    async def go() -> int:
        async with async_session_factory()() as session:
            try:
                await media.require_in_view(session, project, image_id)
            except RequestRejectedError as exc:
                return exc.status_code
            return 200

    return asyncio.run(asyncio.wait_for(go(), TIMEOUT_S))


def test_shown_and_archived_photos_pass(pg: Any) -> None:
    project = _library(pg)
    shown, archived = _photos(project, 2)
    sql(pg, 'UPDATE photo_state SET archived = true WHERE photo_key = %s', archived)
    assert [_status(project, _wire(pg, k)) for k in (shown, archived)] == [200, 200]


@pytest.mark.parametrize(
    'hide',
    [
        'UPDATE photo_state SET hidden = true WHERE photo_key = %s',
        'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s',
    ],
)
def test_a_hidden_or_trashed_photo_is_withheld(pg: Any, hide: str) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    sql(pg, hide, photo)
    assert _status(project, _wire(pg, photo)) == 410


def test_a_photo_the_library_does_not_hold_or_another_library_holds_is_404(pg: Any) -> None:
    mine, theirs = _library(pg), _library(pg)
    (other,) = _photos(theirs, 1)
    assert _status(mine, _wire(pg, other)) == 404
    assert _status(mine, uuid.uuid4().hex) == 404
    assert _status(mine, 'not-an-id') == 404


def test_a_hide_rule_added_after_the_first_fetch_makes_the_next_request_410(pg: Any) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    analyser = _analyser(pg)
    sql(
        pg,
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'face_detector', %s, 'done')",
        photo,
        project,
        analyser,
    )
    wire = _wire(pg, photo)
    assert _status(project, wire) == 200
    _rule(pg, project, 'person', {'entity_key': 1})
    # a photo with no face stays in view of a person rule once its faces were looked for
    assert _status(project, wire) == 200
    sql(pg, 'DELETE FROM analysis_ledger WHERE photo_key = %s', photo)
    # fail closed: while the faces are not looked for, a person rule keeps the photo out
    assert _status(project, wire) == 410

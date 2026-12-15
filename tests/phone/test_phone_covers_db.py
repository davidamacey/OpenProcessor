"""The phone's cover read on a real PostgreSQL (pending the wave run): a library answers only for its own photos in the
phone's view, and every other id (another library's, a hidden, trashed or locked photo, a made-up one) comes back
covered whole with no box, so the read tells a caller nothing about photos it cannot see. The decisions of the service
are in ``test_covers_offline.py``; the plan of its statement is in ``tests/db/test_phone_covers_plans.py``."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.db.repos import privacy_policies
from src.db.session import async_session_factory, project_tx
from src.domain.privacy_display import PrivacyValues
from src.schemas.curation.phone_covers import PhoneCover, PhoneCoverRequest
from src.services.phone import covers
from tests.phone.test_sync_marks import _analyser, _library, _photos


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60


def _wire(pg: Any, photo: int) -> str:
    return sql(pg, 'SELECT image_id FROM photos WHERE photo_key = %s', photo)[0][0].hex


def _ask(project: uuid.UUID, *ids: str) -> dict[str, PhoneCover]:
    async def go() -> dict[str, PhoneCover]:
        async with async_session_factory()() as session:
            answer = await covers.read(session, project, PhoneCoverRequest(image_ids=list(ids)))
        return {c.image_id: c for c in answer.items}

    return asyncio.run(asyncio.wait_for(go(), TIMEOUT_S))


def _blur_faces(project: uuid.UUID) -> None:
    async def go() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await privacy_policies.put_policy(
                session,
                project,
                plate_mode='off',
                raw_retention_days=None,
                actions=PrivacyValues(face_in_app='blur'),
                expected_revision=0,
                by='test',
            )

    asyncio.run(asyncio.wait_for(go(), TIMEOUT_S))


def test_a_photo_in_view_under_show_is_answered_with_nothing_to_draw(pg: Any) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    wire = _wire(pg, photo)
    assert _ask(project, wire)[wire] == PhoneCover(image_id=wire, redact=[], redact_pending=False)


def test_another_librarys_photo_a_made_up_id_and_a_malformed_one_are_covered_whole(pg: Any) -> None:
    mine, theirs = _library(pg), _library(pg)
    (other,) = _photos(theirs, 1)
    foreign, made_up = _wire(pg, other), uuid.uuid4().hex
    answers = _ask(mine, foreign, made_up, 'not-an-id')
    assert [a.redact_pending for a in answers.values()] == [True, True, True]
    assert all(a.redact == [] for a in answers.values())


@pytest.mark.parametrize(
    'withhold',
    [
        'UPDATE photo_state SET hidden = true WHERE photo_key = %s',
        'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s',
        # a locked photo is hidden too (ck_photo_state_locked_hidden)
        'UPDATE photo_state SET locked = true, hidden = true WHERE photo_key = %s',
    ],
)
def test_a_photo_the_phone_may_not_see_is_covered_whole(pg: Any, withhold: str) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    sql(pg, withhold, photo)
    wire = _wire(pg, photo)
    assert _ask(project, wire)[wire].redact_pending


def test_a_covered_face_is_pending_until_the_faces_are_looked_for(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', '1')
    project = _library(pg)
    (photo,) = _photos(project, 1)
    _blur_faces(project)
    wire = _wire(pg, photo)
    assert _ask(project, wire)[wire].redact_pending
    sql(
        pg,
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'face_detector', %s, 'done')",
        photo,
        project,
        _analyser(pg),
    )
    assert not _ask(project, wire)[wire].redact_pending

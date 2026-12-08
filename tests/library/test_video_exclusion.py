"""A person's rules and purge hold for videos as they do for photos, whole video (database tier, pending the wave run).

Run: ``.venv/bin/python -m pytest tests/library/test_video_exclusion.py -m db -q --no-cov``. What is proved: an
exemplar placed in a person makes the whole video the person's, so a ``hide`` rule leaves the video out of the view
and out of created outputs while a ``block`` rule keeps it in the view and out of created outputs
(``src/domain/library_visibility.py``); a video the tracks job has not finished is not eligible for a created output
while a person rule exists (its ``face_grouping`` ledger row is not ``done``); forgetting a person removes every face
of their tracks and their vectors, not only the exemplar.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from db._library_people_seed import blend, look, put_faces
from library._video_people_world import VideoWorld

from src.db import vector_ddl
from src.db.repos.analysers import LedgerEntry, face_detector_analyser, record_ledger
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.services import engine_inference
from src.services.erasure import files, runner
from src.services.face_identity.assignment import assign_new_faces
from src.services.library import exclusion_filters, exclusions, query
from src.services.library.video.face_track_list import read_video_face_tracks
from src.services.library.video.face_tracks import write_tracks


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.db


@pytest.fixture
def v(pg, bound_async_engine) -> VideoWorld:
    return VideoWorld(pg)


def _in_a_person(v: VideoWorld) -> tuple[int, int, list[int]]:
    """A person of three stills, a video of two tracks of that person (the second track of two faces), the video
    tracked and placed; the person, the video's photo and its faces."""
    person = v.w.person()
    for face in put_faces(v.w, [(look(0), 100 + i) for i in range(3)]):
        v.w.assign(face, person)
        v.w.prototype(face, person)
    faces = [
        v.face(0.0, blend(look(0), look(5), 0.9), 1, quality=0.9),
        v.face(60.0, blend(look(0), look(6), 0.9), 2, quality=0.9),
        v.face(62.0, blend(look(0), look(7), 0.9), 2, quality=0.5),
    ]

    async def place(session: AsyncSession) -> None:
        await write_tracks(session, v.w.project, v.video)

    v.w.run(place)
    v.w.run(lambda s: assign_new_faces(s, v.w.project, [v.video]))
    v.w.sql(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at, media_kind) '
        "VALUES (%s, %s, 1, now(), 'video') ON CONFLICT (photo_key) DO UPDATE SET media_kind = 'video'",
        v.video, v.w.project,
    )  # fmt: skip
    return person, v.video, faces


def _rule(v: VideoWorld, person: int, level: str) -> None:
    entity_id = str(v.w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0][0])
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': 'person', 'subject': {'person_id': entity_id}, 'level': level}
    )

    async def create() -> None:
        async with async_session_factory()() as session:
            await exclusions.create_rule(session, v.w.project, request)

    with v.w.bound():
        asyncio.run(create())


def _kept(v: VideoWorld) -> tuple[list[int], list[int]]:
    """The videos the view keeps and the ones a created output may use, of the one video."""

    async def read() -> tuple[list[int], list[int]]:
        async with async_session_factory()() as session, project_tx(session, v.w.project):
            scope = await query.library_scope(session, v.w.project)
            viewed = await exclusion_filters.visible_photo_keys(session, v.w.project, [v.video])
            created = await exclusion_filters.created_photo_keys(session, scope, [v.video])
            return viewed, created

    with v.w.bound():
        return asyncio.run(read())


def test_a_hide_rule_on_a_person_in_one_track_hides_the_whole_video(v: VideoWorld) -> None:
    person, video, faces = _in_a_person(v)
    assert v.w.state(faces[0])[0] == person  # the exemplar of the first track is the person's
    assert _kept(v) == ([video], [video])
    _rule(v, person, 'hide')
    assert _kept(v) == ([], [])


def test_a_block_rule_keeps_the_video_in_the_view_and_out_of_created_outputs(v: VideoWorld) -> None:
    person, video, _ = _in_a_person(v)
    _rule(v, person, 'block')
    assert _kept(v) == ([video], [])


def test_a_video_whose_tracks_are_not_done_is_not_eligible_while_a_person_rule_exists(
    v: VideoWorld,
) -> None:
    person = v.w.person()
    for face in put_faces(v.w, [(look(0), 100 + i) for i in range(3)]):
        v.w.assign(face, person)
        v.w.prototype(face, person)
    v.face(0.0, look(9), 1)  # a stranger: the exemplar will not be placed in the person
    v.w.sql(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at, media_kind) '
        "VALUES (%s, %s, 1, now(), 'video') ON CONFLICT (photo_key) DO UPDATE SET media_kind = 'video'",
        v.video, v.w.project,
    )  # fmt: skip

    # the analysis job finished: only the tracks job's row is open
    async def analysed(session: AsyncSession) -> None:
        detector = await face_detector_analyser(
            session, engine_inference.face_spec(engine_inference.FACE_CONFIDENCE)
        )
        await record_ledger(
            session, v.w.project, [LedgerEntry(v.video, 'face_detector', detector, 'done')]
        )

    v.w.run(analysed)
    _rule(v, person, 'block')
    assert v.w.ledger(v.video) == 'pending'
    assert _kept(v) == ([v.video], [])  # not processed: out of created outputs, in the view
    v.w.run(lambda s: write_tracks(s, v.w.project, v.video))
    v.w.run(lambda s: assign_new_faces(s, v.w.project, [v.video]))
    assert v.w.ledger(v.video) == 'done'
    assert _kept(v) == ([v.video], [v.video])


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


def test_forgetting_a_person_removes_every_face_of_their_tracks_and_their_vectors(
    v: VideoWorld, front: MagicMock
) -> None:
    person, _video, faces = _in_a_person(v)
    job = uuid.uuid4()
    v.w.sql(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
        job, v.w.project,
    )  # fmt: skip
    mate = faces[2]  # the second face of the second track: no state, no claim of its own
    assert v.w.sql('SELECT count(*) FROM face_state WHERE face_key = %s', mate) == [(0,)]
    asyncio.run(runner.erase_person(job, v.w.project, person, keep_faces=False))
    assert v.w.sql('SELECT count(*) FROM faces WHERE photo_key = %s', v.video) == [(0,)]
    assert v.w.sql('SELECT count(*) FROM video_face_tracks WHERE photo_key = %s', v.video) == [(0,)]
    assert v.w.record.lock_key is not None
    table = vector_ddl.qualified_of(v.w.record.lock_key, v.w.space)
    left = v.w.sql(f'SELECT count(*) FROM {table} WHERE subject_key = ANY(%s)', faces)
    assert left == [(0,)]


# --- GET {L}/videos/{image_id}/face_tracks: a person the library leaves out leaks through no track --------------


def _face_tracks(v: VideoWorld) -> Any:
    return v.w.run(
        lambda s: read_video_face_tracks(s, v.w.project, v.image_id, cursor=None, limit=50)
    )


def _person_and_a_stranger(v: VideoWorld) -> tuple[int, int, int]:
    """A person of three stills; a video whose tracks 1 (the person) and 2 (a stranger nobody holds) are written
    and placed; the person and the exemplar faces of the two tracks."""
    person = v.w.person()
    for face in put_faces(v.w, [(look(0), 100 + i) for i in range(3)]):
        v.w.assign(face, person)
        v.w.prototype(face, person)
    ana = v.face(0.0, blend(look(0), look(5), 0.9), 1, quality=0.9)
    stranger = v.face(30.0, look(9), 2, quality=0.9)
    v.w.run(lambda s: write_tracks(s, v.w.project, v.video))
    v.w.run(lambda s: assign_new_faces(s, v.w.project, [v.video]))
    v.w.sql(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at, media_kind) '
        "VALUES (%s, %s, 1, now(), 'video') ON CONFLICT (photo_key) DO UPDATE SET media_kind = 'video'",
        v.video, v.w.project,
    )  # fmt: skip
    assert v.w.state(ana)[0] == person
    assert v.w.state(stranger)[0] is None
    return person, ana, stranger


def test_the_face_tracks_list_every_track_the_person_or_nobody_holds(v: VideoWorld) -> None:
    person, ana, stranger = _person_and_a_stranger(v)
    answer = _face_tracks(v)
    assert [(t.track_no, t.person_id is not None) for t in answer.tracks] == [(1, True), (2, False)]
    ids = {
        f: to_wire(v.w.sql('SELECT face_id FROM faces WHERE face_key = %s', f)[0][0])
        for f in (ana, stranger)
    }
    assert [t.exemplar_face_id for t in answer.tracks] == [ids[ana], ids[stranger]]
    assert answer.tracks[0].state in ('assigned', 'confirmed')
    assert person


def test_a_hidden_person_leaks_through_no_face_track_but_the_strangers_track_stays(
    v: VideoWorld,
) -> None:
    person, _ana, stranger = _person_and_a_stranger(v)
    v.w.sql('UPDATE entity_state SET hidden = true WHERE entity_key = %s', person)
    answer = _face_tracks(v)
    assert [t.track_no for t in answer.tracks] == [2]
    assert answer.tracks[0].person_id is None
    assert stranger


def test_a_hide_rule_on_the_person_leaves_the_whole_video_not_found(v: VideoWorld) -> None:
    person, _ana, _stranger = _person_and_a_stranger(v)
    _rule(v, person, 'hide')
    assert _face_tracks(v) is None


def test_a_block_rule_on_the_person_keeps_the_video_and_its_tracks_in_the_view(
    v: VideoWorld,
) -> None:
    person, _ana, _stranger = _person_and_a_stranger(v)
    _rule(v, person, 'block')
    assert [t.track_no for t in _face_tracks(v).tracks] == [1, 2]

"""People in video against a real PostgreSQL (database tier, pending the wave run).

Run: ``.venv/bin/python -m pytest tests/library/test_video_people.py -m db -q --no-cov``. What is proved: the tracks
job writes one track per tracker track with its exemplar and folds only the exemplars into ``face_state``; a re-run
changes nothing; a person who leaves and returns (two tracks, two frames) is one person while two faces of one
frame never share a person (the same-frame rule) and a still keeps the same-photo rule; a video waits out of the
assignment's work list until its tracks exist and its ``face_grouping`` row is ``done`` only after the exemplars
were placed.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from db._library_people_seed import blend, look, put_faces
from library._video_people_world import VideoWorld

from src.db.repos import person_faces
from src.domain.wire_ids import to_wire
from src.services.face_identity.assignment import assign_new_faces
from src.services.library.video.face_tracks import write_tracks
from src.services.library.video.people import read_video_people


pytestmark = pytest.mark.db


@pytest.fixture
def v(pg, bound_async_engine) -> VideoWorld:
    return VideoWorld(pg)


def _tracks(v: VideoWorld) -> int:
    return v.w.run(lambda session: write_tracks(session, v.w.project, v.video))


def _person(v: VideoWorld, axis: int) -> int:
    """A person of three stills of one look, each a reference face, as a grouping run leaves it."""
    person = v.w.person()
    for face in put_faces(v.w, [(look(axis), 100 + axis * 10 + i) for i in range(3)]):
        v.w.assign(face, person)
        v.w.prototype(face, person)
    return person


def test_one_track_per_tracker_track_with_its_exemplar_and_only_exemplars_have_a_state(
    v: VideoWorld,
) -> None:
    f = [
        v.face(0.0, look(0), 1, quality=0.5),
        v.face(2.0, look(0), 1, quality=0.9),
        v.face(4.0, look(0), 1, quality=0.3),
        v.face(0.0, look(1), 2, quality=0.4),
        v.face(2.0, look(1), 2, quality=0.2),
    ]
    assert _tracks(v) == 2
    assert v.tracks() == [(1, f[1], 3), (2, f[3], 2)]
    assert v.states() == [f[1], f[3]]


def test_a_second_run_changes_nothing_and_keeps_the_exemplar(v: VideoWorld) -> None:
    f = [v.face(0.0, look(0), 1, quality=0.5), v.face(2.0, look(0), 1, quality=0.9)]
    _tracks(v)
    first = (v.tracks(), v.states())
    v.w.sql(
        'UPDATE faces SET quality = 0.99 WHERE face_key = %s', f[0]
    )  # a better face appears later
    _tracks(v)
    assert (v.tracks(), v.states()) == first


def test_a_face_the_tracker_never_followed_is_a_track_of_its_own_and_a_cut_ends_a_track(
    v: VideoWorld,
) -> None:
    a = v.face(0.0, look(0), 1)
    b = v.face(10.0, look(0), 1, segment=1)  # the same tracker number after a cut
    c = v.face(5.0, look(1), None)
    assert _tracks(v) == 3
    assert {(t[1], t[2]) for t in v.tracks()} == {(a, 1), (b, 1), (c, 1)}
    assert len({t[0] for t in v.tracks()}) == 3


def test_a_video_with_no_face_is_done_at_once(v: VideoWorld) -> None:
    assert _tracks(v) == 0
    assert v.w.ledger(v.video) == 'done'


def test_a_person_who_leaves_and_returns_is_one_person_but_two_faces_of_a_frame_are_not(
    v: VideoWorld,
) -> None:
    person = _person(v, 0)
    first = v.face(0.0, blend(look(0), look(5), 0.9), 1)
    again = v.face(60.0, blend(look(0), look(6), 0.9), 2)  # two tracks, two frames
    twin_a = v.face(120.0, blend(look(0), look(7), 0.9), 3, quality=0.9)
    twin_b = v.face(120.0, blend(look(0), look(8), 0.9), 4, quality=0.8)  # the same frame
    assert _tracks(v) == 4
    outcome = v.w.run(lambda s: assign_new_faces(s, v.w.project, [v.video]))
    assert not outcome.skipped
    assert v.w.state(first) == (person, 'assigned')
    assert v.w.state(again) == (person, 'assigned')
    assert sorted([v.w.state(twin_a)[0] is not None, v.w.state(twin_b)[0] is not None]) == [
        False,
        True,
    ]
    assert v.w.ledger(v.video) == 'done'


def test_a_still_with_two_look_alikes_still_keeps_them_apart(v: VideoWorld) -> None:
    person = _person(v, 0)
    faces = put_faces(v.w, [(blend(look(0), look(5), 0.9), 1), (blend(look(0), look(6), 0.9), 1)])
    v.w.run(lambda s: assign_new_faces(s, v.w.project, [v.w.photo(1)]))
    assert sorted(v.w.state(f)[0] is not None for f in faces) == [False, True]
    assert {v.w.state(f)[0] for f in faces} <= {person, None}


def test_a_video_leaves_the_assignment_work_list_until_its_tracks_exist(v: VideoWorld) -> None:
    v.face(0.0, look(0), 1)

    def waiting() -> list[int]:
        return v.w.run(lambda s: person_faces.pending_photos(s, v.w.project, after=0, limit=10))

    assert waiting() == []
    _tracks(v)
    assert waiting() == [v.video]


# --- the people reads count exemplars and stills only ------------------------------------------------------------


def _video_person(v: VideoWorld) -> tuple[int, list[int]]:
    """A person of two stills and the exemplar of a video track of three faces; the person, the track's faces."""
    person = v.w.person()
    for face in put_faces(v.w, [(look(0), 100), (look(0), 101)]):
        v.w.assign(face, person)
    faces = [
        v.face(0.0, look(0), 1, quality=0.5),
        v.face(2.0, look(0), 1, quality=0.9),
        v.face(4.0, look(0), 1, quality=0.3),
    ]
    _tracks(v)
    v.w.assign(faces[1], person)
    return person, faces


def test_a_persons_faces_are_the_stills_plus_the_exemplars_and_no_other_face_of_a_track(
    v: VideoWorld,
) -> None:
    from src.services.face_identity.persons import faces_of_person

    person, faces = _video_person(v)
    found = v.w.run(lambda s: faces_of_person(s, v.w.project, person))
    assert found.n_faces == 3  # two stills and one exemplar, not the track's three faces
    assert faces[1] in found.face_keys
    assert faces[0] not in found.face_keys
    assert found.n_photos == 3


def test_the_faces_no_person_holds_do_not_count_the_other_faces_of_a_track(v: VideoWorld) -> None:
    from src.db.repos import library_people_reads as reads

    v.face(0.0, look(0), 1, quality=0.5)
    v.face(2.0, look(0), 1, quality=0.9)
    v.face(4.0, look(0), 1, quality=0.3)
    _tracks(v)  # one exemplar, unassigned; the two others have no state
    unheld = v.w.run(lambda s: reads.unassigned_faces(s, v.w.project))
    assert unheld.n == 1
    again = v.w.run(lambda s: person_faces.unheld_faces_since(s, v.w.project, 0, cap=100))
    assert again == 1


def test_the_batch_grouping_makes_a_person_of_the_tracks_of_one_video(v: VideoWorld) -> None:
    from src.services.face_identity.grouping import plan_people, read_decisions, read_world

    exemplars = [v.face(10.0 * n, blend(look(0), look(n), 0.95), n) for n in (1, 2, 3)]
    _tracks(v)

    async def plan(session: Any) -> Any:
        decisions = await read_decisions(session, v.w.project)
        world = await read_world(session, v.w.project, decisions)
        return world, plan_people(world, decisions.closed)

    world, planned = v.w.run(plan)
    assert [f.face_key for f in world.faces] == exemplars  # only the exemplars are read
    members = {e.face_key: e.slot for e in planned.edges if e.analyser == 'face_grouping'}
    assert set(members) == set(exemplars)
    assert len(set(members.values())) == 1  # one person: three tracks, three frames


# --- a yes or a no on a video face is one on its track -----------------------------------------------------------


def test_a_no_on_a_face_of_a_track_removes_the_person_from_the_track(v: VideoWorld) -> None:
    import asyncio

    from src.domain.wire_ids import to_wire
    from src.schemas.curation.library_people import FaceActRequest
    from src.services.library.people import edits

    person, faces = _video_person(v)
    entity_id = str(v.w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0][0])
    mate_id = to_wire(v.w.sql('SELECT face_id FROM faces WHERE face_key = %s', faces[0])[0][0])
    assert v.w.state(faces[1]) == (person, 'assigned')
    with v.w.bound():
        done = asyncio.run(
            edits.decide_faces(
                v.w.project, entity_id, FaceActRequest(face_ids=[mate_id]), confirm=False
            )
        )
    assert done.n_faces == 1
    assert v.w.state(faces[1])[0] != person  # the exemplar, and so the track, left the person
    assert faces[0] not in v.states()  # the face named never got a state of its own
    # the other way: a yes on a non-exemplar face confirms the exemplar
    with v.w.bound():
        asyncio.run(
            edits.decide_faces(
                v.w.project, entity_id, FaceActRequest(face_ids=[mate_id]), confirm=True
            )
        )
    assert v.w.state(faces[1]) == (person, 'confirmed')
    assert faces[0] not in v.states()


# --- GET {L}/videos/{image_id}/people ---------------------------------------------------------------------------


def _people_of(v: VideoWorld) -> Any:
    v.w.sql(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at, media_kind) '
        "VALUES (%s, %s, 1, now(), 'video') ON CONFLICT (photo_key) DO UPDATE SET media_kind = 'video'",
        v.video, v.w.project,
    )  # fmt: skip
    return v.w.run(lambda s: read_video_people(s, v.w.project, v.image_id))


def test_a_persons_page_lists_the_video_with_the_span_of_each_track_and_leaves_a_hidden_person_out(
    v: VideoWorld,
) -> None:
    person = v.w.person()
    v.w.name(person, 'Ana')
    for face in put_faces(v.w, [(look(0), 100 + i) for i in range(3)]):
        v.w.assign(face, person)
        v.w.prototype(face, person)
    v.face(0.0, blend(look(0), look(5), 0.9), 1)
    v.face(2.0, blend(look(0), look(5), 0.9), 1)
    v.face(62.0, blend(look(0), look(6), 0.9), 2)
    _tracks(v)
    v.w.run(lambda s: assign_new_faces(s, v.w.project, [v.video]))
    answer = _people_of(v)
    assert answer is not None
    assert answer.image_id == to_wire(v.image_id)
    (ana,) = answer.people
    assert ana.name == 'Ana'
    assert [(s.start_s, s.end_s, s.words) for s in ana.spans] == [
        (0.0, 2.0, '0:00 to 0:02'),
        (62.0, 64.0, '1:02 to 1:04'),
    ]
    v.w.sql('UPDATE entity_state SET hidden = true WHERE entity_key = %s', person)
    assert _people_of(v).people == []


def test_a_person_in_a_video_shows_the_face_of_their_best_track_from_that_video(
    v: VideoWorld,
) -> None:
    person = v.w.person()
    v.w.name(person, 'Ana')
    for face in put_faces(v.w, [(look(0), 100 + i) for i in range(3)]):
        v.w.assign(face, person)
        v.w.prototype(face, person)
    v.face(0.0, blend(look(0), look(5), 0.9), 1, quality=0.5)
    v.face(2.0, blend(look(0), look(5), 0.9), 1, quality=0.6)
    best = v.face(62.0, blend(look(0), look(6), 0.9), 2, quality=0.95)
    _tracks(v)
    v.w.run(lambda s: assign_new_faces(s, v.w.project, [v.video]))
    answer = _people_of(v)
    assert answer is not None
    (ana,) = answer.people
    face_id = v.w.sql('SELECT face_id FROM faces WHERE face_key = %s', best)[0][0]
    assert ana.cover_url is not None
    assert re.search(
        rf'/library/faces/{to_wire(face_id)}/thumbnail\?c=[0-9a-f]{{12}}$', ana.cover_url
    )


def test_a_video_not_yet_tracked_answers_no_one_and_says_where_its_analysis_stands(
    v: VideoWorld,
) -> None:
    answer = _people_of(v)
    assert answer is not None
    assert answer.people == []
    v.w.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', v.video)
    assert _people_of(v) is None

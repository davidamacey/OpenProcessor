"""Draw a face the detector missed (``POST {L}/photos/{image_id}/faces``).

Offline: the request's shape and refusals, the route's registration, the engine pass with a fake (the
detection that overlaps the drawn box is the face, with its box, landmarks and vector; none is a face
with the drawn box and nothing the detector did not say), the sentence and the operation's kind. Against
PostgreSQL 18 (pending the wave run, ``-m db``): a found and a not-found face are both kept and named,
the second without a vector; a drawn face is human-confirmed and survives a regrouping; undo removes the
face and its vector and withdraws the claims; a person made by name is listed by the people screens.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _route_helpers import api_routes
from pydantic import ValidationError

from src.db.repos import faces_drawn as repo
from src.domain import face_draw, people_words as words
from src.domain.box_overlap import iou
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.library_operations import (
    FACE_DRAW,
    LIBRARY_OPERATION_KINDS,
    OPERATION_SENTENCES,
    PERSON_OPERATION_KINDS,
)
from src.domain.person_identity import passes_gate
from src.main import app
from src.schemas.curation.library_people import PhotoFaceDrawn, PhotoFaceDrawRequest
from src.services import engine_faces, engine_inference
from src.services.library.people import faces_drawn as service
from tests._fake_args import fake_photo_source


PERSON = '0192f0a0-0000-7000-8000-000000000001'
PHOTO = SimpleNamespace(
    photo_key=7,
    image_id=uuid.UUID(int=7),
    storage_key='source/a/b.jpg',
    size_bytes=10,
    imohash='ab',
    content_sha256='cd' * 32,
    width=4000,
    height=3000,
)
BOX = [0.40, 0.40, 0.60, 0.60]
LANDMARKS = [0.45, 0.45, 0.55, 0.45, 0.50, 0.50, 0.46, 0.56, 0.54, 0.56]


def _faces(*boxes: list[float], template: list[float] | None = None) -> dict[str, Any]:
    """The engine's answer: detections at ``boxes``, then (as the engine ends its faces) the drawn
    box's template face at ``template``, score 0."""
    faces: list[dict[str, Any]] = [
        {'box': b, 'landmarks': LANDMARKS, 'score': 0.31, 'quality': 0.8, 'region': None}
        for b in boxes
    ]
    if template is not None:
        faces.append(
            {'box': template, 'landmarks': LANDMARKS, 'score': 0.0, 'quality': 0.5, 'region': 0}
        )
    return {
        'status': 'success',
        'num_faces': len(faces),
        'faces': faces,
        'embeddings': [[float(i)] * 4 for i, _ in enumerate(faces)],
        'orig_shape': (3000, 4000),
    }


def _engine(monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any]) -> list[float]:
    asked: list[float] = []

    async def detect(data: Any, confidence: float, **kw: Any) -> dict[str, Any]:
        asked.append(confidence)
        assert isinstance(data, PhotoFile)
        assert kw.get('regions') == [BOX], 'the engine also looks inside the drawn box'
        return answer

    monkeypatch.setattr(engine_inference, 'detect_faces', detect)
    return asked


# --- the request ----------------------------------------------------------------------------------


def test_a_box_outside_the_photo_is_refused() -> None:
    for box in ([0.1, 0.1, 1.2, 0.5], [-0.1, 0.1, 0.5, 0.5], [0.5, 0.5, 0.4, 0.9]):
        with pytest.raises(ValidationError, match='box must be'):
            PhotoFaceDrawRequest(box=box, person_id=PERSON)


def test_the_request_names_a_person_or_a_new_name_never_both_or_neither() -> None:
    PhotoFaceDrawRequest(box=BOX, person_id=PERSON)
    PhotoFaceDrawRequest(box=BOX, name='Grandma')
    for who in ({}, {'person_id': PERSON, 'name': 'Grandma'}):
        with pytest.raises(ValidationError, match='person_id or name'):
            PhotoFaceDrawRequest(box=BOX, **who)


def test_the_route_is_a_post_under_the_library_that_answers_the_drawn_face() -> None:
    found = [
        r
        for r in api_routes(app)
        if r.path == '/curation/projects/{project}/library/photos/{image_id}/faces'
    ]
    assert [sorted(r.methods) for r in found] == [['POST']]
    route = found[0].original_route
    assert route.response_model is PhotoFaceDrawn
    assert {d.call.__name__ for d in route.dependant.dependencies} == {
        'require_library',
        '_require_faces_on',
    }


# --- the engine pass ------------------------------------------------------------------------------


def test_the_detection_that_overlaps_the_box_is_the_face_and_the_floor_is_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _engine(monkeypatch, _faces([0.0, 0.0, 0.1, 0.1], [0.42, 0.40, 0.62, 0.60]))
    found = asyncio.run(service._look_for_face(fake_photo_source(PHOTO), BOX))
    assert asked == [face_draw.DRAWN_FACE_CONFIDENCE]
    assert asked[0] < engine_faces.FACE_CONFIDENCE
    assert found is not None
    assert (found.box, found.vector) == ([0.42, 0.40, 0.62, 0.60], [1.0] * 4)


def test_with_no_detection_near_the_box_the_box_s_template_face_gives_the_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine(monkeypatch, _faces([0.0, 0.0, 0.1, 0.1], template=BOX))
    found = asyncio.run(service._look_for_face(fake_photo_source(PHOTO), BOX))
    assert found is not None
    assert (found.box, found.landmarks, found.score, found.quality) == (BOX, None, None, None)
    assert found.vector == [1.0] * 4, 'the template face, not the far detection'


def test_a_detection_beats_the_template_face_of_the_box(monkeypatch: pytest.MonkeyPatch) -> None:
    _engine(monkeypatch, _faces([0.42, 0.40, 0.62, 0.60], template=BOX))
    found = asyncio.run(service._look_for_face(fake_photo_source(PHOTO), BOX))
    assert found is not None
    assert (found.box, found.score, found.vector) == ([0.42, 0.40, 0.62, 0.60], 0.31, [0.0] * 4)


def test_a_photo_the_engine_embedded_nothing_for_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine(monkeypatch, _faces([0.0, 0.0, 0.1, 0.1]))
    assert asyncio.run(service._look_for_face(fake_photo_source(PHOTO), BOX)) is None
    _engine(monkeypatch, _faces())
    assert asyncio.run(service._look_for_face(fake_photo_source(PHOTO), BOX)) is None


def test_the_engine_reads_the_stored_content_of_the_photo() -> None:
    got = asyncio.run(service._photo_file(fake_photo_source(PHOTO)))
    assert got == PhotoFile('source/a/b.jpg', ContentRef(10, 'ab', 'cd' * 32))


# --- a face already there --------------------------------------------------------------------------


def _stored(monkeypatch: pytest.MonkeyPatch, box: list[float], person_key: int | None) -> None:
    async def faces(_s: Any, _p: Any, _k: Any) -> list[dict[str, Any]]:
        return [
            {
                'face_id': uuid.UUID(int=9),
                'bbox': box,
                'person_state': None if person_key is None else 'confirmed',
                'person_entity_key': person_key,
            }
        ]

    async def ends(_s: Any, _p: Any, keys: Any) -> dict[int, tuple[uuid.UUID, str | None]]:
        return {k: (uuid.UUID(int=k), 'Ana') for k in keys}

    monkeypatch.setattr(service.photo_reads, 'photo_faces', faces)
    monkeypatch.setattr(service.photo_reads, 'merged_person_ends', ends)
    monkeypatch.setattr(service, 'async_session_factory', _fake_sessions)
    monkeypatch.setattr(service, 'project_tx', _fake_tx)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_a: Any) -> None:
        return None


def _fake_sessions() -> Any:
    return _Session


def _fake_tx(*_a: Any) -> _Session:
    return _Session()


def _refuse(box: list[float]) -> None:
    asyncio.run(service._refuse_a_duplicate(uuid.UUID(int=1), fake_photo_source(PHOTO), box))


def test_a_box_on_a_face_already_there_is_refused_with_the_persons_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import RequestRejectedError

    _stored(monkeypatch, [0.40, 0.40, 0.60, 0.60], 5)
    with pytest.raises(RequestRejectedError) as refused:
        _refuse([0.41, 0.41, 0.61, 0.61])
    assert refused.value.status_code == 409
    assert refused.value.detail['message'] == words.face_exists('Ana')


def test_the_duplicate_threshold_is_an_overlap_of_one_half() -> None:
    assert face_draw.DUPLICATE_IOU == 0.5


def test_a_box_at_half_overlap_is_a_duplicate_and_just_under_it_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.exceptions import RequestRejectedError

    _stored(monkeypatch, [0.0, 0.0, 0.5, 0.5], None)
    assert iou([0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 1.0]) == 0.5  # exact in binary
    with pytest.raises(RequestRejectedError) as refused:
        _refuse([0.0, 0.0, 0.5, 1.0])
    assert refused.value.detail['message'] == words.face_exists(None)
    _refuse([0.0, 0.0, 0.5, 1.0625])  # 0.47: a different face


# --- the row --------------------------------------------------------------------------------------


def test_a_face_no_detection_found_is_the_drawn_box_with_no_detection_numbers() -> None:
    row = service._row(uuid.UUID(int=1), fake_photo_source(PHOTO), BOX, None)
    assert (row.landmarks, row.det_score, row.quality, row.yaw_deg) == (None, None, None, None)
    assert (list(row.bbox), row.side_px) == (BOX, 800)  # 0.2 of 4000 px: the longer side


def test_a_template_face_is_the_drawn_box_with_no_detection_numbers() -> None:
    found = service._Detection(BOX, None, None, None, [0.0])
    row = service._row(uuid.UUID(int=1), fake_photo_source(PHOTO), BOX, found)
    assert (row.landmarks, row.det_score, row.quality, row.yaw_deg) == (None, None, None, None)
    assert (list(row.bbox), row.side_px) == (BOX, 800)


def test_a_found_face_keeps_the_detections_box_landmarks_and_score() -> None:
    found = service._Detection([0.42, 0.40, 0.62, 0.60], LANDMARKS, 0.31, 0.8, [0.0])
    row = service._row(uuid.UUID(int=1), fake_photo_source(PHOTO), BOX, found)
    assert (list(row.bbox), list(row.landmarks or []), row.det_score) == (
        found.box,
        LANDMARKS,
        0.31,
    )
    assert row.yaw_deg is not None
    assert (row.landmarks is None) == (row.det_score is None)  # ck_faces_detection_pair


def test_the_faces_analyser_is_a_kind_the_schema_allows() -> None:
    from src.db.models.analysis import ANALYSER_KINDS

    assert repo.ANALYSER_KIND in ANALYSER_KINDS


def test_a_drawn_face_with_no_score_passes_the_gate_as_confirmed() -> None:
    assert passes_gate(
        None, service._row(uuid.UUID(int=1), fake_photo_source(PHOTO), BOX, None).side_px
    )


# --- the words and the operation ------------------------------------------------------------------


def test_the_sentence_for_a_face_with_no_match_data_names_the_person() -> None:
    assert words.no_vector('Ana') == (
        'Saved. This face has no match data, so it is not used to find more of Ana.'
    )
    assert 'this person' in words.no_vector(None)


def test_the_toast_sentences_are_served_with_the_person_named() -> None:
    assert words.face_added('Ana') == 'Face added to Ana.'
    assert words.face_added(None) == 'Face added.'
    assert words.face_removed() == 'Face removed.'


def test_the_drawn_answer_always_carries_a_sentence_and_the_undo_answer_may() -> None:
    from src.schemas.curation.library_metadata import MetadataOpResponse

    with pytest.raises(ValidationError):
        PhotoFaceDrawn.model_validate(
            {**PhotoFaceDrawn.model_json_schema()['examples'][0], 'sentence': None}
        )
    undone = MetadataOpResponse(
        dry_run=False, n_media=1, samples=[], op_id='x', job_id=None, sentence=words.face_removed()
    )
    assert undone.sentence == 'Face removed.'
    assert (
        MetadataOpResponse(dry_run=False, n_media=0, samples=[], op_id='x', job_id=None).sentence
        is None
    )


def test_drawing_a_face_is_a_person_operation_the_library_undoes() -> None:
    assert FACE_DRAW in LIBRARY_OPERATION_KINDS
    assert FACE_DRAW in PERSON_OPERATION_KINDS  # it holds the people lock
    assert OPERATION_SENTENCES[FACE_DRAW]({'n_photos': 1}) == 'Added a face by hand to 1 photo'


# --- the database (pending the wave run) ----------------------------------------------------------


@pytest.fixture
def world(pg, bound_async_engine) -> Any:
    from db._library_people_seed import new_people_world

    return new_people_world(pg)


def _draw(
    world: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    n: int,
    found: bool,
    template: bool = False,
    **who: str,
) -> PhotoFaceDrawn:
    """Draw ``BOX`` on photo ``n``: the engine finds the face (a 512-wide vector), gives only the
    box's template face (``template``), or embeds nothing."""
    photo = world.photo(n)
    image_id = world.sql('SELECT image_id FROM photos WHERE photo_key = %s', photo)[0][0].hex
    vector = np.eye(512, dtype=np.float32)[n].tolist()
    answer = _faces(BOX) if found else _faces(template=BOX if template else None)
    answer['embeddings'] = [vector] if found or template else []

    async def detect(*_a: Any, **_k: Any) -> dict[str, Any]:
        return answer

    async def file(_source: Any) -> PhotoFile:
        return PhotoFile('source/x.jpg', ContentRef(1, 'ab', 'cd' * 32))

    monkeypatch.setattr(engine_inference, 'detect_faces', detect)
    monkeypatch.setattr(service, '_photo_file', file)
    with world.bound():
        return asyncio.run(
            service.draw_face(world.project, image_id, PhotoFaceDrawRequest(box=BOX, **who))
        )


def _face_row(world: Any, answer: PhotoFaceDrawn) -> tuple[Any, ...]:
    return world.sql(
        'SELECT f.face_key, f.landmarks, f.det_score, a.kind FROM faces f '
        'JOIN analysers a USING (analyser_id) WHERE f.face_id = %s::uuid',
        answer.face.face_id,
    )[0]


def _vectors(world: Any, face_key: int) -> int:
    (table,) = world.sql(
        "SELECT vector_table FROM embedding_spaces WHERE project_id = %s AND target = 'face'",
        world.project,
    )[0]
    return world.sql(f'SELECT count(*) FROM {table} WHERE subject_key = %s', face_key)[0][
        0
    ]  # the test's own table name


@pytest.mark.db
def test_a_found_face_and_a_not_found_face_are_both_kept_and_named(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _draw(world, monkeypatch, n=1, found=True, name='Grandma')
    second = _draw(world, monkeypatch, n=2, found=False, person_id=first.person.person_id)
    key1, marks1, score1, kind1 = _face_row(world, first)
    key2, marks2, score2, kind2 = _face_row(world, second)
    assert kind1 == kind2 == 'face_drawn'
    assert (first.has_vector, first.sentence) == (True, words.face_added('Grandma'))
    assert marks1 is not None
    assert score1 is not None
    assert (second.has_vector, marks2, score2) == (False, None, None)
    assert second.sentence == words.no_vector('Grandma')
    assert (_vectors(world, key1), _vectors(world, key2)) == (1, 0)
    assert second.person.person_id == first.person.person_id
    third = _draw(world, monkeypatch, n=3, found=False, template=True, name='Grandpa')
    key3, marks3, score3, _kind3 = _face_row(world, third)
    assert (third.has_vector, marks3, score3) == (True, None, None)
    assert _vectors(world, key3) == 1
    assert second.person.name == 'Grandma'
    state = world.sql('SELECT person_state FROM face_state WHERE face_key = ANY(%s)', [key1, key2])
    assert sorted(s[0] for s in state) == ['confirmed', 'confirmed']
    assert second.person.photo_count == 2


@pytest.mark.db
def test_a_drawn_face_survives_a_regrouping_run(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.face_identity.grouping import plan_people, read_decisions, read_world

    drawn = _draw(world, monkeypatch, n=1, found=True, name='Grandma')
    key = _face_row(world, drawn)[0]

    async def read(session: Any) -> Any:
        decisions = await read_decisions(session, world.project)
        return await read_world(session, world.project, decisions), decisions

    run_world, decisions = world.run(read)
    assert key in run_world.confirmed
    assert run_world.anchors[key] is not None
    plan = plan_people(run_world, decisions.closed)
    moved = [e for e in plan.edges if e.face_key == key and e.analyser == 'face_grouping']
    assert moved == []  # a confirmed face gets no placing edge: no run takes it away
    world.fold([key])
    assert world.state(key)[1] == 'confirmed'


@pytest.mark.db
def test_undo_removes_the_face_its_vector_and_the_person_it_made(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.library import operations

    drawn = _draw(world, monkeypatch, n=1, found=True, name='Grandma')
    key = _face_row(world, drawn)[0]
    with world.bound():
        undone = asyncio.run(operations.undo_operation(world.project, drawn.op_id))
    assert undone.n_media == 1
    assert world.sql('SELECT count(*) FROM faces WHERE face_key = %s', key)[0][0] == 0
    assert _vectors(world, key) == 0
    assert world.sql('SELECT count(*) FROM face_state WHERE face_key = %s', key)[0][0] == 0
    live = world.sql(
        "SELECT count(*) FROM claims c WHERE c.op_id = %s::uuid AND c.kind <> 'withdraw' AND NOT EXISTS "
        '(SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)',
        drawn.op_id,
    )
    assert live[0][0] == 0
    # an operation already undone answers n_media = 0 (operations.undo_operation): the undo is repeatable
    with world.bound():
        again = asyncio.run(operations.undo_operation(world.project, drawn.op_id))
    assert again.n_media == 0


@pytest.mark.db
def test_a_box_on_an_unknown_photo_or_for_an_unknown_person_is_404(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.core.exceptions import RequestRejectedError

    with world.bound(), pytest.raises(RequestRejectedError) as gone:
        asyncio.run(
            service.draw_face(
                world.project, uuid.uuid4().hex, PhotoFaceDrawRequest(box=BOX, name='Ana')
            )
        )
    assert gone.value.status_code == 404
    with pytest.raises(RequestRejectedError) as nobody:
        _draw(world, monkeypatch, n=1, found=True, person_id=str(uuid.uuid4()))
    assert nobody.value.status_code == 404
    # the module's database holds the faces of its earlier tests: count this library's own
    assert world.sql('SELECT count(*) FROM faces WHERE project_id = %s', world.project)[0][0] == 0
    assert (
        world.sql(
            "SELECT count(*) FROM label_operations WHERE project_id = %s AND kind = 'face_draw'",
            world.project,
        )[0][0]
        == 0
    )

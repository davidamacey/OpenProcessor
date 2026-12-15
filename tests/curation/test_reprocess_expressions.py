"""The ``expressions`` reprocess scope (plan 17 section 3.5): the faces a photo already has are judged with no detector
run, so the scores land on the faces that are there and nothing else moves. Offline: the database layer and the engine are
faked, so what is proved is the scope's own rule; the statements are ``tests/db/test_face_score_plans.py`` (pending wave).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.core.exceptions import EngineUnavailableError
from src.db.repos.face_scores import StoredFace
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services.curation import reprocess_expressions as rx
from src.services.curation.ingest import CurationIngestService
from src.services.curation.reprocess_models import ReprocessScopeResult
from tests._fake_args import fake_as


PROJECT = uuid.uuid4()
W, H = 1000, 800
POINTS = (0.2, 0.2, 0.3, 0.2, 0.25, 0.25, 0.21, 0.3, 0.29, 0.3)


def _face(
    key: int,
    photo: int = 1,
    *,
    box: tuple[float, float, float, float] = (0.1, 0.1, 0.3, 0.4),
    drawn: bool = False,
) -> StoredFace:
    return StoredFace(photo, key, box, None if drawn else POINTS, W, H)


def _photos(*keys: int) -> list[Any]:
    return [SimpleNamespace(photo_key=k, image_id=f'i{k}', storage_key=f'k/{k}') for k in keys]


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> None:
    async def values(_project: Any) -> Any:
        return SimpleNamespace(faces_enabled=True)

    monkeypatch.setattr(rx, 'library_values', values)
    monkeypatch.setattr(rx, 'faces_on', lambda _v: True)

    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield None

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(rx, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(rx, 'project_tx', tx)
    monkeypatch.setattr(rx, 'current_project_id', lambda: PROJECT)


# -- the plan -------------------------------------------------------------------------------------


def test_the_plan_names_the_stored_faces_in_pixels_and_runs_no_faces_branch() -> None:
    given = rx._given(_face(5))
    assert given is not None
    assert given.box == pytest.approx((100.0, 80.0, 300.0, 320.0))
    assert given.landmarks == pytest.approx(
        (200.0, 160.0, 300.0, 160.0, 250.0, 200.0, 210.0, 240.0, 290.0, 240.0)
    )
    plan = rx.expressions_plan([given])
    assert plan.branches == ('expressions',)
    assert plan.faces is None
    again = wire.parse_plan(plan.to_json(), has_boxes=False)
    assert again.expressions is not None
    assert again.expressions.given is not None
    assert len(again.expressions.given) == 1


def test_a_face_a_person_drew_is_not_judged() -> None:
    assert rx._given(_face(5, drawn=True)) is None
    assert rx._machine([_face(5, drawn=True), _face(6)]) == [_face(6)]


def test_a_box_with_no_area_is_not_judged() -> None:
    assert rx._given(_face(5, box=(0.2, 0.2, 0.2, 0.4))) is None


def test_the_scores_follow_the_faces_the_plan_named_and_an_unjudged_row_is_empty() -> None:
    outputs = {
        engine_out.FACE_EXPRESSIONS: np.array([[0.9, 0.1], [np.nan, np.nan]], np.float32),
        engine_out.FACE_EXPRESSED: np.array([True, False], np.bool_),
    }
    got = rx._scores_of(outputs, [11, 12])
    assert got[11] == pytest.approx((0.9, 0.1))
    assert got[12] == (None, None)


def test_a_tensor_of_the_wrong_length_is_a_failure() -> None:
    from src.utils.upstream_errors import UpstreamError

    outputs = {
        engine_out.FACE_EXPRESSIONS: np.zeros((1, 2), np.float32),
        engine_out.FACE_EXPRESSED: np.ones(1, np.bool_),
    }
    with pytest.raises(UpstreamError):
        rx._scores_of(outputs, [11, 12])


# -- the counts -------------------------------------------------------------------------------------


def test_the_counts_take_the_machine_faces_the_scores_judged() -> None:
    faces = (
        _face(1, box=(0.1, 0.1, 0.3, 0.35)),  # 200 px: main
        _face(2, box=(0.5, 0.1, 0.65, 0.3)),  # 150 px: main
        _face(
            3, box=(0.0, 0.0, 0.9, 0.9), drawn=True
        ),  # a face a person drew: no part of the counts
    )
    read = rx.PhotoRead(faces, {1: (0.9, 0.1), 2: (0.1, 0.9)})
    row = rx._trait_row(read, 7, 4)
    assert row == {
        'photo_key': 7,
        'analyser_id': 4,
        'judged_faces': 2,
        'closed_faces': 1,
        'smiling_faces': 1,
    }


def test_a_photo_with_no_machine_face_has_a_row_of_zeros() -> None:
    row = rx._trait_row(rx.PhotoRead((_face(3, drawn=True),), {}), 7, 4)
    assert (row['judged_faces'], row['closed_faces'], row['smiling_faces']) == (0, 0, 0)


# -- the engine call --------------------------------------------------------------------------------


class _Engine:
    """``call_engine`` as a recorder: the answer names the faces of the plan it was sent."""

    def __init__(self, fail: Any = None) -> None:
        self.plans: list[wire.EnginePlan] = []
        self.fail = fail

    async def __call__(self, _client: Any, _file: Any, plan: wire.EnginePlan, **_kw: Any) -> Any:
        self.plans.append(plan)
        if self.fail is not None:
            return self.fail
        n = len(plan.expressions.given or ()) if plan.expressions else 0
        outputs = {
            engine_out.FACE_EXPRESSIONS: np.tile(np.array([0.8, 0.2], np.float32), (n, 1)),
            engine_out.FACE_EXPRESSED: np.ones(n, np.bool_),
        }
        return SimpleNamespace(branches={'expressions': ('ok', '')}, outputs=outputs)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> _Engine:
    eng = _Engine()

    async def file_for(_key: str) -> object:
        return object()

    monkeypatch.setattr(rx, 'call_engine', eng)
    monkeypatch.setattr(rx, 'photo_file_for_key', file_for)
    return eng


@pytest.mark.asyncio
async def test_only_the_faces_the_detector_found_are_sent_and_scored(engine: _Engine) -> None:
    service = SimpleNamespace(frame_engine=object())
    faces = [_face(5), _face(6, drawn=True), _face(7)]
    got = await rx._read(fake_as(CurationIngestService, service), _photos(1)[0], faces)
    assert isinstance(got, rx.PhotoRead)
    [plan] = engine.plans
    assert plan.expressions is not None
    assert plan.expressions.given is not None
    assert len(plan.expressions.given) == 2
    assert sorted(got.scores) == [5, 7]


@pytest.mark.asyncio
async def test_a_photo_with_no_machine_face_calls_no_engine(engine: _Engine) -> None:
    got = await rx._read(
        fake_as(CurationIngestService, SimpleNamespace()), _photos(1)[0], [_face(6, drawn=True)]
    )
    assert isinstance(got, rx.PhotoRead)
    assert got.scores == {}
    assert engine.plans == []


@pytest.mark.asyncio
async def test_a_failed_branch_is_the_reason_of_a_failed_row(
    monkeypatch: pytest.MonkeyPatch, engine: _Engine
) -> None:
    async def failed(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(branches={'expressions': ('error', 'model_error')}, outputs={})

    monkeypatch.setattr(rx, 'call_engine', failed)
    got = await rx._read(
        fake_as(CurationIngestService, SimpleNamespace(frame_engine=object())),
        _photos(1)[0],
        [_face(5)],
    )
    assert got == 'model_error'


# -- the chunk ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_chunk_reads_only_the_photos_that_wait_and_writes_their_reads(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    async def waiting_among(_s: Any, _p: Any, kind: str, keys: list[int]) -> set[int]:
        assert kind == 'face_expressions'
        return {1, 3}

    async def stored(_s: Any, _p: Any, keys: list[int]) -> list[StoredFace]:
        return [_face(10, 1), _face(30, 3)]

    read: list[int] = []

    async def fake_read(_service: Any, photo: Any, faces: Any) -> rx.PhotoRead:
        read.append(photo.photo_key)
        return rx.PhotoRead(tuple(faces), {})

    written: list[Any] = []

    async def fake_write(reads: dict[int, Any], unread: dict[int, str], _res: Any) -> int:
        written.append((sorted(reads), unread))
        return len(reads)

    monkeypatch.setattr(rx, 'waiting_among', waiting_among)
    monkeypatch.setattr(rx, 'stored_faces', stored)
    monkeypatch.setattr(rx, '_read', fake_read)
    monkeypatch.setattr(rx, '_write', fake_write)
    res = ReprocessScopeResult(scope='expressions')
    await rx.analyse_chunk(fake_as(CurationIngestService, object()), _photos(1, 2, 3, 4), res)
    assert read == [1, 3]
    assert written == [([1, 3], {})]
    assert res.detail['already_done'] == 2
    assert res.queued == 2


@pytest.mark.asyncio
async def test_a_chunk_judges_nothing_once_faces_are_switched_off(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    async def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('a photo was read or written with faces off')

    monkeypatch.setattr(rx, 'faces_on', lambda _v: False)
    for name in ('waiting_among', 'stored_faces', '_read', '_write'):
        monkeypatch.setattr(rx, name, never)
    res = ReprocessScopeResult(scope='expressions')
    await rx.analyse_chunk(fake_as(CurationIngestService, object()), _photos(1, 2), res)
    assert res.detail == {'faces_off': 2}
    assert res.queued == 0


@pytest.mark.asyncio
async def test_an_engine_that_is_down_raises_and_writes_no_row(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    async def waiting_among(*_a: Any) -> set[int]:
        return {1}

    async def stored(*_a: Any) -> list[StoredFace]:
        return [_face(10, 1)]

    async def down(*_a: Any) -> None:
        raise EngineUnavailableError('the image engine is not ready; retry later')

    async def never(*_a: Any) -> int:
        raise AssertionError('a row was written')

    monkeypatch.setattr(rx, 'waiting_among', waiting_among)
    monkeypatch.setattr(rx, 'stored_faces', stored)
    monkeypatch.setattr(rx, '_read', down)
    monkeypatch.setattr(rx, '_write', never)
    res = ReprocessScopeResult(scope='expressions')
    with pytest.raises(EngineUnavailableError):
        await rx.analyse_chunk(fake_as(CurationIngestService, object()), _photos(1), res)
    assert res.failed == 0


@pytest.mark.asyncio
async def test_a_photo_the_engine_cannot_judge_is_written_failed_with_the_reason(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    async def waiting_among(*_a: Any) -> set[int]:
        return {1}

    async def stored(*_a: Any) -> list[StoredFace]:
        return []

    async def read(*_a: Any) -> str:
        return 'model_error'

    seen: dict[str, Any] = {}

    async def write(reads: dict[int, Any], unread: dict[int, str], _res: Any) -> int:
        seen.update(reads=reads, unread=unread)
        return 1

    monkeypatch.setattr(rx, 'waiting_among', waiting_among)
    monkeypatch.setattr(rx, 'stored_faces', stored)
    monkeypatch.setattr(rx, '_read', read)
    monkeypatch.setattr(rx, '_write', write)
    res = ReprocessScopeResult(scope='expressions')
    await rx.analyse_chunk(fake_as(CurationIngestService, object()), _photos(1), res)
    assert seen == {'reads': {}, 'unread': {1: 'model_error'}}
    assert res.failed == 1


# -- the write ---------------------------------------------------------------------------------------


class _Record:
    def __init__(self) -> None:
        self.scores: list[Any] = []
        self.results: list[Any] = []
        self.ledger: list[Any] = []


@pytest.fixture
def record(monkeypatch: pytest.MonkeyPatch, db: None) -> _Record:
    rec = _Record()

    async def lock_photos(_s: Any, keys: Any) -> list[int]:
        return sorted(keys)

    async def waiting_among(_s: Any, _p: Any, _kind: str, keys: list[int]) -> set[int]:
        return set(keys)

    async def analyser(_s: Any, _spec: Any) -> int:
        return 4

    async def put_scores(_s: Any, _p: Any, scores: Any) -> int:
        rec.scores += list(scores)
        return len(scores)

    async def upsert(_s: Any, _p: Any, writes: Any) -> int:
        rec.results += list(writes)
        return 0

    async def ledger(_s: Any, _p: Any, entries: Any) -> int:
        rec.ledger += list(entries)
        return len(entries)

    monkeypatch.setattr(rx, 'lock_photos', lock_photos)
    monkeypatch.setattr(rx, 'waiting_among', waiting_among)
    monkeypatch.setattr(rx, 'face_expressions_analyser', analyser)
    monkeypatch.setattr(rx, 'put_scores', put_scores)
    monkeypatch.setattr(rx, 'upsert_results', upsert)
    monkeypatch.setattr(rx, 'record_ledger', ledger)
    return rec


@pytest.mark.asyncio
async def test_the_scores_go_onto_the_existing_face_keys_and_a_drawn_face_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, record: _Record
) -> None:
    faces = (_face(5), _face(6, drawn=True), _face(7, box=(0.5, 0.1, 0.55, 0.15)))

    async def stored(*_a: Any) -> list[StoredFace]:
        return list(faces)

    monkeypatch.setattr(rx, 'stored_faces', stored)
    read = rx.PhotoRead(faces, {5: (0.9, 0.1), 7: (None, None)})
    res = ReprocessScopeResult(scope='expressions')
    assert await rx._write({1: read}, {2: 'model_error'}, res) == 2
    assert record.scores == [
        (5, 0.9, 0.1),
        (7, None, None),
    ]  # no row for face 6, no new face row anywhere
    [traits] = record.results
    assert traits.table == 'photo_face_traits'
    assert [r['photo_key'] for r in traits.rows] == [1]
    assert sorted((e.photo_key, e.state, e.reason) for e in record.ledger) == [
        (1, 'done', None),
        (2, 'failed', 'model_error'),
    ]


@pytest.mark.asyncio
async def test_a_photo_whose_faces_changed_since_the_read_is_left_waiting(
    monkeypatch: pytest.MonkeyPatch, record: _Record
) -> None:
    async def stored(*_a: Any) -> list[StoredFace]:
        return [_face(5), _face(9)]  # a face the read did not see

    monkeypatch.setattr(rx, 'stored_faces', stored)
    read = rx.PhotoRead((_face(5),), {5: (0.9, 0.1)})
    res = ReprocessScopeResult(scope='expressions')
    await rx._write({1: read}, {}, res)
    assert record.scores == []
    assert record.ledger == []
    assert res.detail['faces_changed'] == 1

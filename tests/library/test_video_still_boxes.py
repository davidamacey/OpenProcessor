"""The boxes of a video's kept stills (plan 13, card VC7): the window turns the engine's objects and the pose rows of
each kept still into rows of the store, keeps every boxed still while the choice keeps stills for labeling, and
changes nothing while it does not.

Pure ``assemble_window`` cases for the rules, and the job against the recorded-stream fakes for the wiring."""

from __future__ import annotations

import hashlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from _switch_sets import faces_switch
from _video_analyse_fakes import (
    FACTS,
    FakeCtx,
    FakeDb,
    FakeEngine,
    Script,
    World,
    analysis,
    end_event,
    still_event,
)

from src.db.repos.video_still_boxes import StillBoxWrite
from src.domain.video_choice import VideoFacts, resolve_video_choice
from src.services.library.video import analyse_job, analyse_ports
from src.services.library.video.analyse_choice import ChoiceInputs, RunChoice, plan_for
from src.services.library.video.analyse_stills import StillAnalysis, StillBox, StillFailure
from src.services.library.video.analyse_window import Carry, EngineStill, Pick, assemble_window
from tests._fake_args import fake_job_context, fake_session


if TYPE_CHECKING:
    from src.db.repos.video_frames import FrameWrite
    from src.domain.frame_engine_detectors import PoseSpec


CAR = StillBox('object', 'car', (0.1, 0.1, 0.5, 0.5), 0.9, track_no=2)
NO_TRACK = StillBox('object', 'sign', (0.6, 0.1, 0.8, 0.3), 0.7)
PERSON = StillBox('pose', 'person', (0.2, 0.2, 0.4, 0.8), 0.8, keypoints=(0.3, 0.3, 1.0))
POSE_FACTS = VideoFacts(
    FACTS.default_detector,
    FACTS.detectors,
    FACTS.not_detect,
    pose_installed=True,
    segmenter_configured=False,
)


def _still(t_s: float, quality: float, *boxes: StillBox, jpeg: bytes = b'jpeg') -> EngineStill:
    analysis = StillAnalysis([1.0, 0.0], quality, [], [], [])
    return EngineStill(t_s, jpeg, [], analysis, boxes)


def _assemble(
    stills: list[EngineStill],
    *,
    keep_stills: bool,
    base: int = 0,
    carry: Carry | None = None,
    keep_every_still: bool = False,
) -> Any:
    return assemble_window(
        stills,
        [],
        base=base,
        carry=carry or Carry(),
        duration_s=90.0,
        end_s=90.0,
        still_key=lambda t: f'k{t}',
        keep_stills=keep_stills,
        keep_every_still=keep_every_still,
    )


def _frame(done: Any, t_s: float) -> FrameWrite:
    return next(f for f in done.write.frames if f.t_s == t_s)


def test_a_boxed_still_is_kept_while_stills_are_kept_even_when_no_pick_wants_it() -> None:
    stills = [_still(0.0, 5.0), _still(40.0, 1.0, CAR)]
    kept = _assemble(stills, keep_stills=True)
    assert _frame(kept, 40.0).still_key == 'k40.0'
    assert 'k40.0' in kept.to_write


def test_with_the_stills_off_the_same_stream_keeps_what_it_kept_before_and_writes_no_box() -> None:
    stills = [_still(0.0, 5.0), _still(40.0, 1.0, CAR)]
    done = _assemble(stills, keep_stills=False)
    assert _frame(done, 40.0).still_key is None
    assert set(done.to_write) == {'k0.0'}
    assert all(f.boxes == () for f in done.write.frames)


def test_each_source_numbers_its_boxes_from_zero_and_a_track_takes_the_offset() -> None:
    done = _assemble([_still(0.0, 5.0, CAR, NO_TRACK, PERSON)], keep_stills=True, base=10)
    assert _frame(done, 0.0).boxes == (
        StillBoxWrite('object', 0, 12, 'car', (0.1, 0.1, 0.5, 0.5), 0.9),
        StillBoxWrite('object', 1, None, 'sign', (0.6, 0.1, 0.8, 0.3), 0.7),
        StillBoxWrite('pose', 0, None, 'person', (0.2, 0.2, 0.4, 0.8), 0.8, (0.3, 0.3, 1.0)),
    )


def test_the_kept_stills_hash_is_the_hash_of_its_bytes() -> None:
    done = _assemble([_still(0.0, 5.0, jpeg=b'the picture')], keep_stills=False)
    assert _frame(done, 0.0).still_sha256 == hashlib.sha256(b'the picture').hexdigest()


def test_a_still_that_is_not_kept_has_no_hash() -> None:
    done = _assemble([_still(0.0, 5.0), _still(40.0, 1.0)], keep_stills=False)
    assert _frame(done, 40.0).still_sha256 is None


def _poster_replaced(first: StillBox | None) -> list[str]:
    """The keys deleted when a better still replaces the poster candidate of t=0 (boxed or not)."""
    stills = [
        _still(0.0, 1.0, *([first] if first else [])),
        _still(2.0, 5.0),
        _still(4.0, 9.0),
        _still(6.0, 3.0),
    ]
    done = _assemble(stills, keep_stills=True)
    return [*done.to_delete]


def test_a_boxed_poster_candidate_that_a_better_still_replaces_keeps_its_file() -> None:
    assert 'k0.0' not in _poster_replaced(CAR)
    assert 'k0.0' in _poster_replaced(None)


def test_a_choice_with_prompts_keeps_every_analysed_still_and_deletes_none_as_a_superseded_pick() -> (
    None
):
    """Plan 13 section 4.7 (card VC8): the prompt pass looks at every sampled still, boxed or not."""
    stills = [_still(0.0, 1.0), _still(2.0, 5.0), _still(4.0, 9.0), _still(6.0, 3.0)]
    done = _assemble(stills, keep_stills=True, keep_every_still=True)
    assert {f.still_key for f in done.write.frames} == {f'k{t}' for t in (0.0, 2.0, 4.0, 6.0)}
    assert set(done.to_write) == {f'k{t}' for t in (0.0, 2.0, 4.0, 6.0)}
    assert done.to_delete == []
    plain = _assemble(stills, keep_stills=True)
    assert [f.t_s for f in plain.write.frames if f.still_key is None] != []


def test_a_still_the_engine_could_not_analyse_is_not_kept_for_prompts() -> None:
    bad = EngineStill(0.0, b'jpeg', [], StillFailure('engine_unavailable'), ())
    done = _assemble([bad], keep_stills=True, keep_every_still=True)
    assert done.write.frames[0].still_key is None


def test_a_pick_remembers_that_it_is_boxed_and_an_older_checkpoint_holds_none() -> None:
    carry = Carry()
    carry.poster.take(1.0, 2.0, 'k1.0', face=False, boxed=True)
    wire = carry.poster.wire()
    assert wire is not None
    assert Pick.load(wire).boxed is True
    older = {k: v for k, v in wire.items() if k != 'boxed'}
    assert Pick.load(older).boxed is False


def world(*scripts: Script, video: FakeDb | None = None) -> World:
    return World(FakeEngine(scripts), video or FakeDb())


def _keeping(*, pose: bool = False) -> FakeDb:
    db = FakeDb()
    facts_ = POSE_FACTS if pose else FACTS
    stages = ['detect', 'pose'] if pose else ['detect']
    choice = resolve_video_choice(
        stages=stages, keep_stills=True, allowed=faces_switch(True), facts=facts_
    )
    db.inputs = ChoiceInputs(choice, faces_switch(True), facts_)
    return db


async def _run(w: World) -> object:
    return await analyse_job.analyse(FakeCtx(), w.ports(), priority='backlog', copy_failed=False)


@pytest.mark.asyncio
async def test_the_engines_objects_become_boxes_with_the_registrys_spelling_of_the_class() -> None:
    w = world(
        Script(
            [
                still_event(
                    10.0,
                    objects=[
                        (2, 'person', (0.1, 0.1, 0.4, 0.8)),
                        (0, 'traffic light', (0.5, 0.1, 0.6, 0.2)),
                    ],
                ),
                end_event(1, 0.0, 90.0, done=True),
            ]
        ),
        video=_keeping(),
    )
    await _run(w)
    boxes = w.db.frames[10.0].boxes
    assert [(b.source, b.ordinal, b.track_no, b.class_name) for b in boxes] == [
        ('object', 0, 2, 'Person'),
        ('object', 1, None, 'Traffic Light'),
    ]
    assert [round(c, 2) for c in boxes[0].box] == [0.1, 0.1, 0.4, 0.8]
    assert w.db.frames[10.0].still_key == 'stills/0010.0.jpg'


@pytest.mark.asyncio
async def test_the_pose_rows_of_a_still_are_stored_as_pose_boxes_with_their_key_points() -> None:
    w = world(
        Script([still_event(10.0), end_event(1, 0.0, 90.0, done=True)]), video=_keeping(pose=True)
    )
    w.analyses[10.0] = StillAnalysis([1.0, 0.0], 1.0, [], [], [], pose=(PERSON,))
    await _run(w)
    (box,) = w.db.frames[10.0].boxes
    assert (box.source, box.class_name, box.keypoints) == ('pose', 'Person', (0.3, 0.3, 1.0))


@pytest.mark.asyncio
async def test_a_library_that_keeps_no_stills_writes_no_box_and_keeps_no_extra_still() -> None:
    w = world(
        Script(
            [
                still_event(0.0),
                still_event(10.0, objects=[(1, 'person', (0.1, 0.1, 0.4, 0.8))]),
                end_event(1, 0.0, 90.0, done=True),
            ]
        )
    )
    w.analyses[0.0] = analysis(0.0, quality=5.0)
    w.analyses[10.0] = analysis(10.0, quality=1.0)
    await _run(w)
    assert w.db.frames[10.0].still_key is None
    assert all(f.boxes == () for f in w.db.frames.values())


class _Session:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_a: object) -> None:
        return None


def _db(monkeypatch: pytest.MonkeyPatch) -> tuple[analyse_ports._Db, list[tuple[str, str]]]:
    made: list[tuple[str, str]] = []

    async def video_object_analyser(_s: object, model: str) -> int:
        made.append(('video_objects', model))
        return 11

    async def get_or_create_analyser(_s: object, *, kind: str, name: str, **_k: object) -> int:
        made.append((kind, name))
        return 12

    monkeypatch.setattr(analyse_ports, 'video_object_analyser', video_object_analyser)
    monkeypatch.setattr(analyse_ports, 'get_or_create_analyser', get_or_create_analyser)
    ctx = SimpleNamespace(session=_Session)
    db = analyse_ports._Db(fake_job_context(ctx), uuid.uuid4(), uuid.uuid4(), 1, 5, object())
    return db, made


def _plan(db: FakeDb) -> RunChoice:
    plan = plan_for(db.inputs, db.video)
    assert isinstance(plan, RunChoice)
    return plan


@pytest.mark.asyncio
async def test_each_source_a_run_writes_gets_its_own_analyser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, made = _db(monkeypatch)
    pose = SimpleNamespace(model='pose_model', to_json=lambda: {'model': 'pose_model'})
    await db.open_boxes(_plan(_keeping(pose=True)), cast('PoseSpec', pose))
    assert db.box_analysers is not None
    assert db.box_analysers.by_source == {'object': 11, 'pose': 12}
    assert made == [('video_objects', FACTS.default_detector), ('detector', 'pose_model')]


@pytest.mark.asyncio
async def test_a_run_that_keeps_no_stills_opens_no_analyser_and_writes_no_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, made = _db(monkeypatch)
    await db.open_boxes(_plan(FakeDb()), None)
    assert (db.box_analysers, made) == (None, [])


@pytest.mark.asyncio
async def test_a_detect_off_run_has_no_object_analyser(monkeypatch: pytest.MonkeyPatch) -> None:
    db, _ = _db(monkeypatch)
    inputs = ChoiceInputs(
        resolve_video_choice(
            stages=['pose'], keep_stills=True, allowed=faces_switch(True), facts=POSE_FACTS
        ),
        faces_switch(True),
        POSE_FACTS,
    )
    held = FakeDb()
    held.inputs = inputs
    pose = SimpleNamespace(model='pose_model', to_json=dict)
    await db.open_boxes(_plan(held), cast('PoseSpec', pose))
    assert db.box_analysers is not None
    assert set(db.box_analysers.by_source) == {'pose'}


def test_the_pose_rows_of_a_still_are_the_rows_the_photo_path_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config.settings import ServedModels
    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
    from src.services.curation import ingest_pose_items

    monkeypatch.setattr(ingest_pose_items, 'resolve_class_name', lambda _m, _i: 'person')
    spec = wire.PoseSpec(ServedModels.POSE_MODEL, 320, 114)
    outputs = {
        engine_out.POSE_BOXES: np.array([[0.25, 0.25, 0.75, 0.5]], np.float32),
        engine_out.POSE_SCORES: np.array([0.8], np.float32),
        engine_out.POSE_CLASSES: np.array([0], np.int32),
        engine_out.POSE_KEYPOINTS: np.array([[0.4, 0.3, 0.9, 0.6, 0.45, 0.2]], np.float32),
    }
    (row,) = ingest_pose_items.pose_rows(outputs, spec)
    assert (row.label, row.box) == ('person', (0.25, 0.25, 0.75, 0.5))
    assert row.keypoints == pytest.approx((0.4, 0.3, 0.9, 0.6, 0.45, 0.2), rel=1e-6)
    assert row.score == pytest.approx(0.8)


def test_a_still_with_nobody_in_it_has_no_pose_rows() -> None:
    """The engine answers the key points of no person as ``[0, 51]``, which numpy cannot reshape by ``-1``."""
    from src.config.settings import ServedModels
    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
    from src.services.curation import ingest_pose_items

    outputs = {
        engine_out.POSE_BOXES: np.zeros((0, 4), np.float32),
        engine_out.POSE_SCORES: np.zeros(0, np.float32),
        engine_out.POSE_CLASSES: np.zeros(0, np.int32),
        engine_out.POSE_KEYPOINTS: np.zeros((0, 51), np.float32),
    }
    spec = wire.PoseSpec(ServedModels.POSE_MODEL, 320, 114)
    assert ingest_pose_items.pose_rows(outputs, spec) == []


def test_the_pose_rows_refuse_a_class_number_the_model_has_no_name_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
    from src.services.curation import ingest_pose_items
    from src.utils import class_names

    monkeypatch.setattr(class_names, 'get_class_names', lambda _m: {0: 'person'})
    outputs = {
        engine_out.POSE_BOXES: np.array([[0.25, 0.25, 0.75, 0.5]], np.float32),
        engine_out.POSE_SCORES: np.array([0.8], np.float32),
        engine_out.POSE_CLASSES: np.array([3], np.int32),
        engine_out.POSE_KEYPOINTS: np.array([[0.4, 0.3, 0.9]], np.float32),
    }
    with pytest.raises(ValueError, match='no name for class 3'):
        ingest_pose_items.pose_rows(outputs, wire.PoseSpec('pose_model', 320, 114))


@pytest.mark.asyncio
async def test_the_object_analyser_is_of_the_kind_the_closed_list_holds_and_named_by_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.models.analysis import ANALYSER_KINDS
    from src.db.repos import analysers

    seen: dict[str, Any] = {}

    async def get_or_create(_session: object, **kwargs: Any) -> int:
        seen.update(kwargs)
        return 5

    monkeypatch.setattr(analysers, 'get_or_create_analyser', get_or_create)
    assert await analysers.video_object_analyser(fake_session(object()), 'plate_det') == 5
    assert (seen['kind'], seen['name'], seen['version']) == ('video_objects', 'plate_det', '')
    assert seen['kind'] in ANALYSER_KINDS

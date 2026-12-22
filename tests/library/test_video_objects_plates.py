"""The video follow-up pass, step 2: the plates of a video's vehicle tracks are found and read on their best stills (plan 15
section 4.4). No database, no engine: the repository statements, the detector, the readers and the fold are replaced by
recorders; the statements' plans are in ``tests/db/test_video_reads_plans.py`` (pending the wave run)."""

from __future__ import annotations

import io
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from jobs_fakes import FakeJobContext
from PIL import Image

from src.core.exceptions import EngineUnavailableError
from src.db.repos import video_plate_reads as repo
from src.db.repos.video_plate_reads import VehicleStill
from src.db.repos.video_track_places import VideoClock, WaitingVideo
from src.domain.region_text import ocr_reading_row
from src.domain.results import MachineText
from src.services.curation.region_text_reread import Read
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.library.plate_pass import WHOLE_PHOTO
from src.services.library.video import video_plates as plates
from tests._fake_args import fake_paddle_ocr_text_recognizer, fake_region_text_rules


if TYPE_CHECKING:
    from src.services.detection.cascade_detect.region_detector import RegionDetector


PROJECT = uuid.uuid4()
IMAGE = uuid.uuid4()
VIDEO = WaitingVideo(7, 1007)
ANALYSER = 41
BIG = (0.1, 0.1, 0.7, 0.9)  # 600 x 640 px: long enough to be cut out
SMALL = (0.75, 0.1, 0.85, 0.2)  # 100 x 80 px
PLATE = (0.3, 0.7, 0.45, 0.76)  # 48 px high: read
TINY_PLATE = (0.3, 0.7, 0.34, 0.72)  # 16 px high: found, too small to read


def _jpeg(size: tuple[int, int] = (1000, 800)) -> bytes:
    out = io.BytesIO()
    Image.new('RGB', size).save(out, format='JPEG')
    return out.getvalue()


def _candidate(box: tuple[float, float, float, float], score: float = 0.9) -> RegionCandidate:
    return RegionCandidate(bbox_norm=box, score=score, source='plate_detector')


def _vehicle(
    track: int, parent: int, still: str, box: tuple[float, float, float, float]
) -> VehicleStill:
    return VehicleStill(track, parent, 500 + parent, still, float(parent), box)


class _Detector:
    def __init__(self, world: _World) -> None:
        self.world = world

    async def detect_batch_multi(
        self, photo: bytes, boxes: list[tuple[float, float, float, float]]
    ) -> list[list[RegionCandidate]]:
        self.world.detector_calls.append(list(boxes))
        if self.world.engine_down:
            raise EngineUnavailableError('the engine is down')
        return [self.world.finds.get(box, []) for box in boxes]


@dataclass
class _World:
    vehicles: list[VehicleStill] = field(default_factory=list)
    stills: dict[str, bytes] = field(default_factory=dict)
    finds: dict[tuple[float, float, float, float], list[RegionCandidate]] = field(
        default_factory=dict
    )
    engine_down: bool = False
    mode: str = 'raw'
    analysed: bool = True
    parents_gone: bool = False
    detector_calls: list[list[tuple[float, float, float, float]]] = field(default_factory=list)
    read_items: list[Any] = field(default_factory=list)
    written_plates: list[Any] = field(default_factory=list)
    readings: list[Any] = field(default_factory=list)
    folds: list[Any] = field(default_factory=list)
    ledger: list[Any] = field(default_factory=list)
    reading_text: str | None = 'AB123CD'


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    async def vehicle_stills(_s: Any, _photo: int) -> tuple[uuid.UUID | None, list[VehicleStill]]:
        return (IMAGE if w.vehicles else None), w.vehicles

    async def lock_video(_s: Any, _p: Any, _photo: int) -> VideoClock | None:
        return VideoClock(7, None, None, 60.0) if w.analysed else None

    async def mode(_s: Any, _p: Any) -> str:
        return w.mode

    async def lock_parents(_s: Any, keys: Any) -> set[int]:
        return set() if w.parents_gone else set(keys)

    async def replace(
        _s: Any, _p: Any, _photo: int, parents: Any, written: Any, analyser: int, klass: str
    ) -> dict[tuple[int, int], int]:
        assert analyser == ANALYSER
        w.written_plates += list(written)
        return {(x.parent_key, x.ordinal): x.parent_key * 100 + x.ordinal for x in written}

    async def read_item(item: Any, *_a: Any, **_kw: Any) -> list[Read]:
        w.read_items.append(item)
        out = []
        for box in item.boxes:
            rows = (
                [
                    ocr_reading_row(
                        row_reader='ocr',
                        text=w.reading_text,
                        text_raw=w.reading_text,
                        text_frame=w.reading_text,
                        confidence=0.9,
                        conf_char_min=0.8,
                        tier='confident',
                        reader='plate_ocr',
                        reader_version='1',
                        run_id=None,
                    )
                ]
                if w.reading_text
                else []
            )
            out.append(Read(box, rows, 'confident' if rows else 'none'))
        return out

    async def context(_s: Any, _p: Any) -> Any:
        def consensus(readings: Any) -> MachineText | None:
            text = readings[0].text
            return MachineText(
                text=text, fold=text, tier='confident', choice='ocr_only', reader='plate_ocr'
            )

        return SimpleNamespace(text_consensus=consensus)

    async def analyser(_s: Any, **_kw: Any) -> int:
        return 9

    async def record(_s: Any, _p: Any, entries: Any) -> None:
        w.ledger += list(entries)

    async def store_readings(_s: Any, _p: Any, rows: Any) -> None:
        w.readings += list(rows)

    async def fold_readings(_s: Any, rows: Any) -> None:
        w.folds += list(rows)

    monkeypatch.setattr(plates.repo, 'vehicle_stills', vehicle_stills)
    monkeypatch.setattr(plates.places, 'lock_analysed_video', lock_video)
    monkeypatch.setattr(plates.repo, 'plate_mode_for_share', mode)
    monkeypatch.setattr(plates.repo, 'lock_parents', lock_parents)
    monkeypatch.setattr(plates, 'replace_region_boxes', replace)
    monkeypatch.setattr(plates, 'read_item', read_item)
    monkeypatch.setattr(plates, 'fold_context', context)
    monkeypatch.setattr(plates, 'get_or_create_analyser', analyser)
    monkeypatch.setattr(plates, 'record_ledger', record)
    monkeypatch.setattr(plates.texts, 'store_readings', store_readings)
    monkeypatch.setattr(plates.texts, 'fold_readings', fold_readings)
    return w


def _counts() -> dict[str, int]:
    return dict.fromkeys(plates.OWN_COUNTS, 0)


def _plan() -> plates.ReadPlan:
    from src.config.library_plates import LIBRARY_PLATE_PROFILE

    return plates.ReadPlan(
        LIBRARY_PLATE_PROFILE, fake_region_text_rules(object()), ANALYSER, frozenset()
    )


async def _run(
    w: _World, counts: dict[str, int] | None = None, ctx: FakeJobContext | None = None
) -> bool | None:
    async def read_still(key: str) -> bytes:
        try:
            return w.stills[key]
        except KeyError:
            raise FileNotFoundError(key) from None

    return await plates.read_video(
        ctx or FakeJobContext(),
        PROJECT,
        VIDEO,
        _plan(),
        read_still,
        cast('RegionDetector', _Detector(w)),
        fake_paddle_ocr_text_recognizer(object()),
        counts if counts is not None else _counts(),
    )


def _two_vehicles_on_one_still(w: _World) -> None:
    w.vehicles = [_vehicle(1, 10, 'a/k1.jpg', BIG), _vehicle(2, 11, 'a/k1.jpg', SMALL)]
    w.stills = {'a/k1.jpg': _jpeg()}


@pytest.mark.asyncio
async def test_one_detector_call_per_still_with_the_vehicles_cut_and_the_whole_still(
    world: _World,
) -> None:
    _two_vehicles_on_one_still(world)
    await _run(world)
    assert world.detector_calls == [[BIG, WHOLE_PHOTO]], 'only the long vehicle is cut out'


@pytest.mark.asyncio
async def test_tracks_on_different_stills_are_searched_each_on_its_own_still(world: _World) -> None:
    world.vehicles = [_vehicle(1, 10, 'a/k1.jpg', BIG), _vehicle(2, 11, 'a/k2.jpg', BIG)]
    world.stills = {'a/k1.jpg': _jpeg(), 'a/k2.jpg': _jpeg()}
    await _run(world)
    assert len(world.detector_calls) == 2


@pytest.mark.asyncio
async def test_a_plate_the_whole_still_shows_goes_to_the_vehicle_that_holds_it_and_is_read_from_the_stills_key(
    world: _World,
) -> None:
    _two_vehicles_on_one_still(world)
    world.finds = {WHOLE_PHOTO: [_candidate(PLATE)]}
    counts = _counts()

    assert await _run(world, counts) is True

    (written,) = world.written_plates
    assert (written.parent_key, written.frame_key, written.track_no, written.ordinal) == (
        10,
        510,
        1,
        0,
    )
    assert tuple(written.box) == pytest.approx(PLATE)
    (item,) = world.read_items
    assert (item.image_id, item.storage_key, item.bbox) == (
        plates.to_wire(IMAGE),
        'a/k1.jpg',
        BIG,
    )
    assert [b.bbox for b in item.boxes] == [pytest.approx(PLATE)]
    assert counts['boxes_found'] == 1
    assert counts['boxes_asked'] == 1


@pytest.mark.asyncio
async def test_the_readings_are_stored_and_the_plate_carries_the_folded_one(world: _World) -> None:
    _two_vehicles_on_one_still(world)
    world.finds = {WHOLE_PHOTO: [_candidate(PLATE)]}

    await _run(world)

    (row,) = world.readings
    assert (row.still_box_key, row.reader, row.text, row.tier) == (
        1000,
        'ocr',
        'AB123CD',
        'confident',
    )
    (fold,) = world.folds
    assert (fold.still_box_key, fold.text, fold.text_fold, fold.tier) == (
        1000,
        'AB123CD',
        'AB123CD',
        'confident',
    )
    assert [(e.kind, e.state, e.reason, e.analyser_id) for e in world.ledger] == [
        ('video_object_reads', 'done', None, ANALYSER)
    ]


@pytest.mark.asyncio
async def test_a_plate_that_reads_as_nothing_is_stored_without_a_reading(world: _World) -> None:
    _two_vehicles_on_one_still(world)
    world.finds = {WHOLE_PHOTO: [_candidate(PLATE)]}
    world.reading_text = None
    await _run(world)
    assert len(world.written_plates) == 1
    assert world.readings == []
    assert world.folds == []


@pytest.mark.asyncio
async def test_a_plate_too_small_to_read_is_a_box_with_no_reading_and_says_so_in_the_ledger(
    world: _World,
) -> None:
    _two_vehicles_on_one_still(world)
    world.finds = {WHOLE_PHOTO: [_candidate(TINY_PLATE)]}
    counts = _counts()
    await _run(world, counts)
    assert len(world.written_plates) == 1
    assert world.read_items == []
    assert world.ledger[0].reason == 'below_read_floor'
    assert counts['below_read_floor'] == 1


@pytest.mark.asyncio
async def test_a_video_with_no_vehicle_still_settles_with_no_vehicle_and_no_engine_call(
    world: _World,
) -> None:
    counts = _counts()
    assert await _run(world, counts) is True
    assert world.detector_calls == []
    assert [(e.state, e.reason) for e in world.ledger] == [('done', 'no_vehicle')]
    assert counts['no_vehicle'] == 1


@pytest.mark.asyncio
async def test_vehicles_with_no_plate_settle_with_no_plate(world: _World) -> None:
    _two_vehicles_on_one_still(world)
    assert await _run(world) is True
    assert [(e.state, e.reason) for e in world.ledger] == [('done', 'no_plate')]


@pytest.mark.asyncio
async def test_an_engine_that_is_down_raises_and_nothing_is_written(world: _World) -> None:
    _two_vehicles_on_one_still(world)
    world.engine_down = True
    with pytest.raises(EngineUnavailableError):
        await _run(world)
    assert (world.written_plates, world.ledger) == ([], [])


@pytest.mark.asyncio
async def test_a_mode_turned_off_during_the_engine_call_writes_no_reading(world: _World) -> None:
    _two_vehicles_on_one_still(world)
    world.finds = {WHOLE_PHOTO: [_candidate(PLATE)]}
    world.mode = 'off'
    counts = _counts()
    assert await _run(world, counts) is False
    assert (world.written_plates, world.readings, world.folds, world.ledger) == ([], [], [], [])
    assert counts['mode_off'] == 1


@pytest.mark.asyncio
async def test_a_video_whose_analysis_was_rewound_is_written_as_nothing(world: _World) -> None:
    _two_vehicles_on_one_still(world)
    world.analysed = False
    counts = _counts()
    assert await _run(world, counts) is False
    assert world.ledger == []
    assert counts['not_analysed'] == 1


@pytest.mark.asyncio
async def test_a_vehicle_box_a_window_rewrote_while_the_engine_worked_writes_nothing(
    world: _World,
) -> None:
    _two_vehicles_on_one_still(world)
    world.parents_gone = True
    counts = _counts()
    assert await _run(world, counts) is False
    assert (world.written_plates, world.ledger) == ([], [])
    assert counts['changed_skipped'] == 1


@pytest.mark.asyncio
async def test_a_kept_still_that_is_gone_is_counted_and_the_others_are_still_read(
    world: _World,
) -> None:
    world.vehicles = [_vehicle(1, 10, 'a/gone.jpg', BIG), _vehicle(2, 11, 'a/k2.jpg', BIG)]
    world.stills = {'a/k2.jpg': _jpeg()}
    world.finds = {WHOLE_PHOTO: [_candidate(PLATE)]}
    counts = _counts()
    assert await _run(world, counts) is True
    assert counts['file_missing'] == 1
    assert len(world.detector_calls) == 1
    assert world.ledger[0].reason == 'file_missing'


@pytest.mark.asyncio
async def test_a_job_asked_to_stop_leaves_the_video_open(world: _World) -> None:
    _two_vehicles_on_one_still(world)
    ctx = FakeJobContext()
    ctx.cancel_now()
    assert await _run(world, ctx=ctx) is None
    assert (world.detector_calls, world.ledger) == ([], [])


@pytest.mark.asyncio
async def test_at_most_sixteen_vehicles_of_a_still_are_searched_largest_first(
    world: _World,
) -> None:
    world.vehicles = [
        _vehicle(n, 100 + n, 'a/k1.jpg', (0.0, 0.0, 0.01 + n * 0.01, 0.01 + n * 0.01))
        for n in range(20)
    ]
    world.stills = {'a/k1.jpg': _jpeg()}
    await _run(world)
    (call,) = world.detector_calls
    assert len(call) == 1  # nothing long enough to cut: the whole still only
    assert len(plates.group_stills(world.vehicles)[0].vehicles) == 16
    assert plates.group_stills(world.vehicles)[0].vehicles[0].track_no == 19


def test_the_steps_analyser_changes_with_the_detector_and_the_readers() -> None:
    from src.config.library_plates import LIBRARY_PLATE_PROFILE
    from src.db.repos.analysers import config_sha256

    base = plates.params_of(LIBRARY_PLATE_PROFILE, line_reader_installed=True)
    assert config_sha256(base) != config_sha256(
        plates.params_of(LIBRARY_PLATE_PROFILE, line_reader_installed=False)
    )
    assert set(base) == {'boxes', 'read'}


def test_the_work_list_is_the_ledger_of_the_reads_kind() -> None:
    assert repo.KIND == 'video_object_reads'


# the job: step 2 of the pass


class _JobCtx(FakeJobContext):
    async def client(self, _name: str) -> object:
        return object()


@dataclass
class _JobWorld:
    waiting: dict[int, int] = field(default_factory=dict)
    places_waiting: dict[int, int] = field(default_factory=dict)
    placed: list[int] = field(default_factory=list)
    read: list[int] = field(default_factory=list)
    unsettled: set[int] = field(default_factory=set)
    skip: str | None = None
    lists_asked: list[tuple[str, int]] = field(default_factory=list)


@pytest.fixture
def job_world(monkeypatch: pytest.MonkeyPatch) -> _JobWorld:
    from contextlib import asynccontextmanager, contextmanager

    from src.services.library.video import objects_job as job

    w = _JobWorld()

    @asynccontextmanager
    async def bound(_ctx: object):
        yield PROJECT

    @contextmanager
    def pool(_engine: object):
        yield

    async def skip(_s: Any, _p: Any) -> str | None:
        return w.skip

    async def places_analyser(_s: Any) -> int:
        return 5

    async def make_plan(_s: Any, _profile: Any) -> plates.ReadPlan:
        return _plan()

    async def needing_places(
        _s: Any, _p: Any, *, analyser_id: int, after_video_key: int = 0, limit: int
    ) -> list[WaitingVideo]:
        w.lists_asked.append(('places', after_video_key))
        keys = sorted(k for k in w.places_waiting if k > after_video_key)[:limit]
        return [WaitingVideo(k, w.places_waiting[k]) for k in keys]

    async def needing_reads(
        _s: Any, _p: Any, *, analyser_id: int, after_video_key: int = 0, limit: int
    ) -> list[WaitingVideo]:
        w.lists_asked.append(('plates', after_video_key))
        keys = sorted(k for k in w.waiting if k > after_video_key)[:limit]
        return [WaitingVideo(k, w.waiting[k]) for k in keys]

    async def place_video(_s: Any, _p: Any, photo_key: int, **_kw: Any) -> int | None:
        key = next(k for k, ph in w.places_waiting.items() if ph == photo_key)
        w.placed.append(key)
        del w.places_waiting[key]
        return 1

    async def read_video(
        _ctx: Any,
        _p: Any,
        video: WaitingVideo,
        _plan: Any,
        _still: Any,
        _detector: Any,
        _ocr: Any,
        counts: dict[str, int],
    ) -> bool | None:
        w.read.append(video.video_key)
        if video.video_key in w.unsettled:
            return False
        del w.waiting[video.video_key]
        counts['videos'] += 1
        return True

    async def policy(_s: Any, _p: Any) -> str:
        return 'store'

    async def lock(_s: Any, _keys: Any) -> None:
        return None

    async def pool_for_job(_ctx: object) -> object:
        return object()

    monkeypatch.setattr(job, 'bound_job_project', bound)
    monkeypatch.setattr(job, '_plates_skip', skip)
    monkeypatch.setattr(job.settings_repo, 'location_policy_for_write', policy)
    monkeypatch.setattr(job, 'lock_photos', lock)
    monkeypatch.setattr(job.track_places, 'places_analyser', places_analyser)
    monkeypatch.setattr(job.track_places, 'place_video', place_video)
    monkeypatch.setattr(job.places, 'videos_needing_places', needing_places)
    monkeypatch.setattr(job.reads, 'videos_needing_reads', needing_reads)
    monkeypatch.setattr(job.video_plates, 'make_plan', make_plan)
    monkeypatch.setattr(job.video_plates, 'read_video', read_video)
    monkeypatch.setattr(job, 'still_reader', lambda: None)
    monkeypatch.setattr(job, 'RegionDetector', lambda _profile: object())
    monkeypatch.setattr(job, 'PaddleOcrTextRecognizer', lambda _profile: object())
    monkeypatch.setattr(job, 'model_pool_for_job', pool_for_job)
    monkeypatch.setattr(job, 'job_frame_engine_pool', pool)
    monkeypatch.setattr(job, 'job_model_pool', pool)
    return w


@pytest.mark.asyncio
async def test_the_plates_of_the_waiting_videos_are_read_after_their_tracks_are_placed(
    job_world: _JobWorld,
) -> None:
    from src.services.library.video import objects_job as job

    job_world.places_waiting[1] = 1001
    job_world.waiting = {3: 1003, 4: 1004}
    result = await job.run_job(_JobCtx(project_id=PROJECT))
    assert job_world.read == [3, 4]
    assert isinstance(result, dict)
    assert result['videos'] == 1
    assert result['plates_videos'] == 2


@pytest.mark.asyncio
async def test_a_library_with_plates_off_runs_no_step_2_and_reads_no_work_list(
    job_world: _JobWorld,
) -> None:
    from src.services.library.video import objects_job as job

    job_world.skip = job.STAGE_OFF
    job_world.waiting = {3: 1003}
    result = await job.run_job(_JobCtx(project_id=PROJECT))
    assert job_world.read == []
    assert ('plates', 0) not in job_world.lists_asked
    assert result == {'videos': 0, 'tracks': 0, 'not_analysed': 0}


@pytest.mark.asyncio
async def test_a_video_written_as_nothing_is_left_open_and_never_loops_the_step(
    job_world: _JobWorld,
) -> None:
    from src.services.library.video import objects_job as job

    job_world.waiting = {3: 1003, 4: 1004}
    job_world.unsettled = {3}
    await job.run_job(_JobCtx(project_id=PROJECT))
    assert 3 in job_world.waiting
    assert job_world.read.count(3) <= 2


@pytest.mark.asyncio
async def test_a_resumed_job_in_step_2_does_not_place_again(job_world: _JobWorld) -> None:
    from src.services.library.video import objects_job as job

    job_world.places_waiting[1] = 1001
    job_world.waiting = {3: 1003}
    saved = {'step': 'plates', 'after': 0, 'settled': 0}
    await job.run_job(_JobCtx(project_id=PROJECT, resume_from=saved))
    assert job_world.placed == []
    assert job_world.read == [3]


@pytest.mark.asyncio
async def test_the_checkpoint_names_the_step_and_both_steps_counts(job_world: _JobWorld) -> None:
    from src.services.library.video import objects_job as job

    job_world.waiting = {3: 1003}
    ctx = _JobCtx(project_id=PROJECT)
    await job.run_job(ctx)
    last = ctx.checkpoints[-1]
    assert last['step'] == 'plates'
    assert {'places_counts', 'plate_counts', 'counts'} <= set(last)


# what starts the pass


@pytest.fixture
def start_world(job_world: _JobWorld, monkeypatch: pytest.MonkeyPatch) -> _JobWorld:
    from contextlib import asynccontextmanager as acm

    from src.services.library.video import objects_job as job

    @acm
    async def tx(_session: object, _project: uuid.UUID):
        yield

    class _Session:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *_a: object) -> None:
            return None

    monkeypatch.setattr(job, 'async_session_factory', lambda: lambda: _Session())
    monkeypatch.setattr(job, 'project_tx', tx)
    return job_world


@pytest.mark.asyncio
async def test_a_library_with_tracks_to_place_wants_a_run(start_world: _JobWorld) -> None:
    from src.services.library.video import objects_job as job

    start_world.places_waiting[1] = 1001
    assert await job.wants_run(PROJECT) is True


@pytest.mark.asyncio
async def test_a_library_with_plates_to_read_wants_a_run_only_while_the_stage_is_on(
    start_world: _JobWorld,
) -> None:
    from src.services.library.video import objects_job as job

    start_world.waiting = {3: 1003}
    assert await job.wants_run(PROJECT) is True
    start_world.skip = job.STAGE_OFF
    assert await job.wants_run(PROJECT) is False


@pytest.mark.asyncio
async def test_a_library_with_nothing_waiting_wants_no_run(start_world: _JobWorld) -> None:
    from src.services.library.video import objects_job as job

    assert await job.wants_run(PROJECT) is False


@pytest.mark.asyncio
async def test_an_unreachable_frame_engine_is_not_now_and_not_an_error(
    start_world: _JobWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.detection.cascade_detect.ocr_recognizer import OcrUnavailableError
    from src.services.library.video import objects_job as job

    async def down(_s: Any, _p: Any) -> str | None:
        raise OcrUnavailableError('The frame engine is down')

    monkeypatch.setattr(job, '_plates_skip', down)
    assert await job.wants_run(PROJECT) is False


@pytest.mark.asyncio
async def test_turning_plates_back_on_starts_the_pass_with_the_settings_revision_as_its_key(
    start_world: _JobWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.library.video import objects_job as job

    starts: list[tuple[Any, ...]] = []

    async def start(*args: Any, **kw: Any) -> bool:
        starts.append((*args, kw['requested_by']))
        return True

    monkeypatch.setattr(job, 'start_job_or_busy', start)
    start_world.waiting = {3: 1003}
    assert await job.start_for_mode_on(PROJECT, 6) is True
    assert starts == [(PROJECT, job.JOB_KIND, f'{job.JOB_KIND}:mode_on:6', job.REQUESTER)]


@pytest.mark.asyncio
async def test_no_pass_is_started_when_nothing_waits(
    start_world: _JobWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.library.video import objects_job as job

    async def start(*_a: Any, **_kw: Any) -> bool:
        raise AssertionError('nothing waits, so nothing starts')

    monkeypatch.setattr(job, 'start_job_or_busy', start)
    assert await job.start_for_mode_on(PROJECT, 6) is False

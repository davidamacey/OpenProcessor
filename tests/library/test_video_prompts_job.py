"""The prompt job over a video's kept stills (plan 13 section 4.7, card VC8): the active set's targets run on each
kept still through the photo pass's own gate-segment-select step, and the hits are stored as ``open_vocab`` still
boxes. The database, the store and the segmenter are fakes; the real statements are the wave run's
(``tests/db/test_video_prompt_plans.py``)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.job_kinds import KINDS
from src.db.repos.video_prompt_reads import KeptStill
from src.domain.job_failure import JobFailedError
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.open_vocab_set import OpenVocabSet, OpenVocabTarget
from src.services.detection.segmenter_http import SegmenterCallError
from src.services.library.video import prompts_job
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence

    from src.db.repos.video_still_boxes import StillBoxWrite

OUTLINE = ((0.1, 0.1), (0.4, 0.1), (0.4, 0.4))
FORKLIFT = OpenVocabTarget(prompt='forklift', class_name='forklift', mask=True)
PALLET = OpenVocabTarget(prompt='pallet', class_name='pallet', mask=False)


def _candidate(score: float = 0.9) -> RegionCandidate:
    return RegionCandidate(
        (0.1, 0.1, 0.5, 0.5), score, source='sam3', rectangularity=0.8, mask_polygon=OUTLINE
    )


class FakeDb:
    def __init__(self, count: int = 3, on: Mapping[int, tuple[str, ...]] | None = None) -> None:
        self.all = [KeptStill(100 + i, float(i) * 2.0, f'stills/{i}.jpg') for i in range(count)]
        self.on = dict(on or {})
        self.after: list[float] = []
        self.writes: list[Mapping[int, Sequence[StillBoxWrite]]] = []

    async def stills(self, after_t: float) -> list[KeptStill]:
        self.after.append(after_t)
        return [s for s in self.all if s.t_s > after_t][: prompts_job.PAGE]

    async def classes_on(self, frames: Sequence[int]) -> dict[int, tuple[str, ...]]:
        return {f: self.on[f] for f in frames if f in self.on}

    async def write(self, boxed: Mapping[int, Sequence[StillBoxWrite]]) -> None:
        self.writes.append(dict(boxed))


class Segmenter:
    """One answer per prompt of a call, in the prompts' order; ``fail_from`` makes every call from the n-th raise."""

    def __init__(
        self, hits: Mapping[str, list[RegionCandidate]], fail_from: int | None = None
    ) -> None:
        self.hits, self.fail_from = hits, fail_from
        self.calls: list[tuple[list[str], bool]] = []

    async def __call__(
        self, jpeg: bytes, prompts: Sequence[Any], /, *, return_masks: bool
    ) -> list[list[RegionCandidate]]:
        self.calls.append(([p.text for p in prompts], return_masks))
        if self.fail_from is not None and len(self.calls) >= self.fail_from:
            raise SegmenterCallError('segmenter call failed: connection refused')
        return [list(self.hits.get(p.text, ())) for p in prompts]


async def _read(_key: str) -> bytes:
    return b'jpeg'


class Slept:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bound project's registry spells each class with a capital (the registry's own spelling, not the prompt's)."""

    async def resolve(names: Any) -> dict[str, Any]:
        return {n: SimpleNamespace(class_name=n.title()) for n in names}

    monkeypatch.setattr(prompts_job, 'resolve_target_classes', resolve)


def _ov(*targets: OpenVocabTarget) -> OpenVocabSet:
    return OpenVocabSet(name='warehouse', targets=targets)


@pytest.mark.asyncio
async def test_a_hit_is_stored_as_an_open_vocab_still_box_with_the_targets_class_and_a_mask_when_asked() -> (
    None
):
    db = FakeDb(count=1)
    segment = Segmenter({'forklift': [_candidate()], 'pallet': [_candidate(0.8)]})
    result = await prompts_job.run_prompts(
        db, _read, _ov(FORKLIFT, PALLET), segment=segment, sleep=Slept()
    )
    ((frame, boxes),) = db.writes[0].items()
    assert frame == 100
    by_class = {b.class_name: b for b in boxes}
    assert set(by_class) == {'Forklift', 'Pallet'}
    assert all(b.source == 'open_vocab' and b.track_no is None for b in boxes)
    assert by_class['Forklift'].mask_polygon == [0.1, 0.1, 0.4, 0.1, 0.4, 0.4]
    assert by_class['Pallet'].mask_polygon is None
    assert tuple(by_class['Forklift'].box) == (0.1, 0.1, 0.5, 0.5)
    assert result.boxes == 2
    # one call per still, every prompt in it, masks asked because one target wants them
    assert segment.calls == [(['forklift', 'pallet'], True)]


@pytest.mark.asyncio
async def test_a_target_whose_class_was_retired_keeps_its_own_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def resolve(names: Any) -> dict[str, Any]:
        return {n: SimpleNamespace(class_name=n.title()) for n in names if n != 'pallet'}

    monkeypatch.setattr(prompts_job, 'resolve_target_classes', resolve)
    db = FakeDb(count=1)
    segment = Segmenter({'forklift': [_candidate()], 'pallet': [_candidate(0.8)]})
    await prompts_job.run_prompts(db, _read, _ov(FORKLIFT, PALLET), segment=segment, sleep=Slept())
    ((_frame, boxes),) = db.writes[0].items()
    assert {b.class_name for b in boxes} == {'Forklift', 'pallet'}


@pytest.mark.asyncio
async def test_a_discovery_target_is_skipped_on_video_and_reported_never_made_a_class() -> None:
    """A discovery target (no class) is a proposal a person names on photos; on a still it would make a class of the
    prompt text in the labeling project. Only the class target is asked and stored."""
    db = FakeDb(count=1)
    discovery = OpenVocabTarget(prompt='crate', class_name='', mask=False)
    segment = Segmenter({'forklift': [_candidate()], 'crate': [_candidate(0.8)]})
    result = await prompts_job.run_prompts(
        db, _read, _ov(FORKLIFT, discovery), segment=segment, sleep=Slept()
    )
    assert segment.calls == [(['forklift'], True)]
    ((_frame, boxes),) = db.writes[0].items()
    assert [b.class_name for b in boxes] == ['Forklift']
    assert result.skipped_discovery_targets == 1
    assert result.counts()['skipped_discovery_targets'] == 1


@pytest.mark.asyncio
async def test_a_set_of_discovery_targets_alone_asks_and_writes_nothing_and_says_so() -> None:
    db = FakeDb(count=2)
    discovery = OpenVocabTarget(prompt='crate', class_name='', mask=False)
    segment = Segmenter({'crate': [_candidate()]})
    result = await prompts_job.run_prompts(
        db, _read, _ov(discovery), segment=segment, sleep=Slept()
    )
    assert segment.calls == []
    assert db.writes == []
    assert result.counts()['skipped_discovery_targets'] == 1


@pytest.mark.asyncio
async def test_a_still_with_no_hit_is_written_empty_so_an_earlier_set_of_boxes_goes() -> None:
    db = FakeDb(count=2)
    await prompts_job.run_prompts(db, _read, _ov(FORKLIFT), segment=Segmenter({}), sleep=Slept())
    assert db.writes == [{100: [], 101: []}]


@pytest.mark.asyncio
async def test_stills_are_read_in_pages_by_a_time_cursor() -> None:
    db = FakeDb(count=2 * prompts_job.PAGE + 3)
    result = await prompts_job.run_prompts(
        db, _read, _ov(FORKLIFT), segment=Segmenter({}), sleep=Slept()
    )
    assert [len(w) for w in db.writes] == [prompts_job.PAGE, prompts_job.PAGE, 3]
    assert db.after[0] < 0.0
    assert db.after[1:] == [
        db.all[prompts_job.PAGE - 1].t_s,
        db.all[2 * prompts_job.PAGE - 1].t_s,
        db.all[-1].t_s,
    ]
    assert result.stills == 2 * prompts_job.PAGE + 3


@pytest.mark.asyncio
async def test_a_segmenter_outage_writes_nothing_and_fails_the_job_after_the_bounded_retries() -> (
    None
):
    db = FakeDb(count=2)
    segment = Segmenter({'forklift': [_candidate()]}, fail_from=2)
    slept = Slept()
    with pytest.raises(JobFailedError) as err:
        await prompts_job.run_prompts(db, _read, _ov(FORKLIFT), segment=segment, sleep=slept)
    assert err.value.code == 'segmenter_unavailable'
    assert db.writes == [], 'the page is written whole or not at all: an outage is never "no hit"'
    assert len(segment.calls) == 1 + prompts_job.OUTAGE_ATTEMPTS
    assert slept.waits == [5.0, 10.0]


@pytest.mark.asyncio
async def test_an_outage_on_a_later_page_keeps_the_pages_written_and_touches_not_the_failed_one() -> (
    None
):
    db = FakeDb(count=prompts_job.PAGE + 1)
    segment = Segmenter({}, fail_from=prompts_job.PAGE + 1)
    with pytest.raises(JobFailedError):
        await prompts_job.run_prompts(db, _read, _ov(FORKLIFT), segment=segment, sleep=Slept())
    assert len(db.writes) == 1
    assert set(db.writes[0]) == {s.video_frame_key for s in db.all[: prompts_job.PAGE]}


@pytest.mark.asyncio
async def test_a_still_the_store_cannot_read_is_counted_and_never_taken_for_no_hit() -> None:
    db = FakeDb(count=2)

    async def read(key: str) -> bytes:
        if key.endswith('/0.jpg'):
            raise FileNotFoundError(key)
        return b'jpeg'

    result = await prompts_job.run_prompts(
        db, read, _ov(FORKLIFT), segment=Segmenter({}), sleep=Slept()
    )
    assert result.unreadable == 1
    assert list(db.writes[0]) == [101]


@pytest.mark.asyncio
async def test_a_target_with_parent_classes_is_asked_only_on_stills_that_hold_one() -> None:
    db = FakeDb(count=2, on={101: ('car',)})
    truck_only = OpenVocabTarget(
        prompt='forklift', class_name='forklift', parent_classes=('car',), mask=False
    )
    segment = Segmenter({'forklift': [_candidate()]})
    result = await prompts_job.run_prompts(
        db, _read, _ov(truck_only), segment=segment, sleep=Slept()
    )
    assert len(segment.calls) == 1
    assert list(db.writes[0]) == [101]
    assert result.skipped_gate == 1


@pytest.mark.asyncio
async def test_a_cancel_stops_at_a_page_boundary() -> None:
    db = FakeDb(count=1)
    result = await prompts_job.run_prompts(
        db, _read, _ov(FORKLIFT), segment=Segmenter({}), cancelled=lambda: True, sleep=Slept()
    )
    assert result.cancelled
    assert db.writes == []


class _Ctx:
    job_id = uuid.uuid4()
    params = {'image_id': uuid.uuid4().hex}


@pytest.fixture
def _bound(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield uuid.uuid4()

    monkeypatch.setattr(prompts_job, 'bound_job_project', bound)


@pytest.mark.asyncio
@pytest.mark.usefixtures('_bound')
async def test_no_active_set_is_a_no_op_that_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none() -> None:
        return None

    monkeypatch.setattr(prompts_job, 'current_active_set', none)
    done = await prompts_job.run_job(fake_job_context(_Ctx()))
    assert done.result == {'skipped': prompts_job.NO_SET}
    assert not done.with_errors


@pytest.mark.asyncio
@pytest.mark.usefixtures('_bound')
async def test_a_set_with_nothing_enabled_is_a_no_op_that_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def active() -> tuple[OpenVocabSet, int]:
        return _ov(OpenVocabTarget(prompt='forklift', class_name='forklift', enabled=False)), 3

    monkeypatch.setattr(prompts_job, 'current_active_set', active)
    done = await prompts_job.run_job(fake_job_context(_Ctx()))
    assert done.result == {'skipped': prompts_job.NO_TARGETS}


def test_the_kind_is_registered_on_the_open_vocab_queue() -> None:
    kind = KINDS[prompts_job.KIND]
    assert (kind.queue, kind.project_scope, kind.exclusive_scope) == (
        'open_vocab',
        'project',
        'image_id',
    )
    assert not kind.writes_store

"""The re-read job reads the text of accepted stored boxes, validated sets included, and writes only
``box_texts`` rows (the database side is ``tests/db/test_region_text_reread_db.py``).

Canary text only. The repository, the reader and ``apply`` are replaced by fakes that record what
the job asks of them.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.app.resources import AppResources
from src.config import DetectionProfile
from src.db.repos.region_text_reread import ReadableBox, ReadableItem, ReadPage
from src.domain.item_filter import ItemFilter
from src.services.curation import item_cuts, item_selection, region_text_reread as job
from src.services.curation.derived_files import DerivedBusyError
from src.services.curation.item_selection import ItemSelection, filter_where
from src.services.detection.cascade_detect.ocr_recognizer import OcrUnavailableError
from src.services.detection.region_text_read import PairReading
from src.services.models.job_pool import MODEL_CLIENT
from src.tasks.runtime.context import JobResult, Paused, Yield
from tests._fake_args import fake_job_context, fake_session
from tests._server_settings_fake import serve_models_off


PROJECT = uuid.uuid4()
RUN = uuid.uuid4()
CANARY = 'CANARYAAAA01'
ITEM_BBOX = (0.2, 0.2, 0.6, 0.8)
BOX_BBOX = (0.3, 0.5, 0.5, 0.8)


class _Session:
    """Enough of a session for an empty filter, which reads nothing from the database."""

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


def test_the_selection_guard_still_refuses_an_empty_filter() -> None:
    with pytest.raises(ValidationError, match='empty filter selects every item'):
        ItemSelection(filter=ItemFilter())


@pytest.mark.asyncio
async def test_an_empty_filter_has_a_where_that_keeps_hold_out_items_out() -> None:
    where = await filter_where(fake_session(_Session()), PROJECT, ItemFilter())
    assert where.where, 'the hold-out and human-ignored clauses are the lock rule'
    assert item_selection.filter_where is filter_where


def _box(n: int = 1, item: int = 1) -> ReadableBox:
    return ReadableBox(item, f'box-{n}', 100 + n, BOX_BBOX)


def _item(*boxes: ReadableBox, key: int = 1) -> ReadableItem:
    return ReadableItem(key, 'ab' * 16, 'store/photo.jpg', ITEM_BBOX, tuple(boxes))


def _page(
    *items: ReadableItem, typed: int = 0, claim_only: int = 0, seen: int | None = None
) -> ReadPage:
    last = max((i.item_key for i in items), default=0) or None
    return ReadPage(items, len(items) if seen is None else seen, last, typed, claim_only)


@dataclass
class _Ctx:
    """The job context the handler sees: a session, a checkpoint log and the control flags."""

    params: dict[str, Any] = field(default_factory=lambda: {'filter': None})
    resume_from: Any = None
    cancel: bool = False
    pause: bool = False
    slices_left: int | None = None
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    job_id: uuid.UUID = field(default_factory=uuid.uuid4)

    def session(self) -> _Session:
        return _Session()

    async def client(self, name: str) -> object:
        assert name in {job.ENGINE_CLIENT, MODEL_CLIENT}
        return self.pool if name == job.ENGINE_CLIENT else self.frame_engine

    pool: object = field(default_factory=object)
    frame_engine: object = field(default_factory=object)

    def cancelled(self) -> bool:
        return self.cancel

    def paused(self) -> bool:
        return self.pause

    def slice_due(self) -> bool:
        if self.slices_left is None:
            return False
        self.slices_left -= 1
        return self.slices_left <= 0

    async def checkpoint(self, cursor: dict[str, Any]) -> None:
        self.checkpoints.append({**cursor, 'counts': dict(cursor['counts'])})

    async def progress(self, *_a: object, **_k: object) -> None:
        return None


@dataclass
class _World:
    """What the fakes saw and what they answer."""

    pages: list[ReadPage] = field(default_factory=list)
    still: set[tuple[int, str]] | None = None  # None: every box is still what was read
    reading: Any = field(
        default_factory=lambda: SimpleNamespace(
            text=CANARY, raw='canary aaa01', confidence=0.9, char_min=0.8
        )
    )
    reads: list[tuple[float, ...]] = field(default_factory=list)
    applied: list[dict[str, Any]] = field(default_factory=list)
    opened: list[dict[str, Any]] = field(default_factory=list)
    finished: list[dict[str, int]] = field(default_factory=list)
    pool_seen: list[object] = field(default_factory=list)
    frame_engine_seen: list[object] = field(default_factory=list)
    off_seen: list[frozenset[str]] = field(default_factory=list)
    locked: list[list[int]] = field(default_factory=list)
    mode: str = 'any'
    profile: Any = field(
        default_factory=lambda: DetectionProfile(
            name='t', text_crop_margin=0.0, text_confident_char_min=0.5
        )
    )
    raises: Exception | None = None
    cut_asked: list[tuple[float, ...]] = field(default_factory=list)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    @asynccontextmanager
    async def bound(_ctx: object):
        yield PROJECT

    async def profile(*_a: object, **_k: object) -> Any:
        return w.profile

    async def mode(*_a: object, **_k: object) -> str:
        return w.mode

    async def where(*_a: object, **_k: object) -> object:
        return SimpleNamespace(where='', params={})

    async def open_run(*_a: object, **k: object) -> uuid.UUID:
        w.opened.append(k)
        return RUN

    async def finish_run(_s: object, _p: object, _r: object, counts: dict[str, int]) -> bool:
        w.finished.append(dict(counts))
        return True

    async def page(_s: object, _p: object, _w: object, *, after: int) -> ReadPage:
        later = [p for p in w.pages if p.last_key is not None and p.last_key > after]
        return later[0] if later else ReadPage((), 0, None, 0, 0)

    async def unchanged(_s: object, boxes: list[ReadableBox]) -> set[tuple[int, str]]:
        every = {(b.item_key, b.box_id) for b in boxes}
        return every if w.still is None else every & w.still

    async def lock(_s: object, keys: list[int]) -> list[int]:
        w.locked.append(list(keys))
        return keys

    async def apply(
        _s: object, project: uuid.UUID, *, results: list[Any], item_keys: list[int], context: object
    ) -> None:
        assert project == PROJECT
        [write] = results
        assert write.table == 'box_texts'
        w.applied.append({'rows': list(write.rows), 'item_keys': item_keys})

    async def fold(*_a: object, **_k: object) -> object:
        return object()

    async def analyser(
        _s: object, *, kind: str, name: str, version: str, params: dict[str, Any]
    ) -> int:
        assert (kind, params) == ('text_reader', {})
        return 7

    async def read(
        ocr: object, cuts: Any, region: tuple[float, ...], profile_: Any, *, off: frozenset[str]
    ) -> Any:
        w.off_seen.append(off)
        w.pool_seen.append(AppResources.frame_engine_pool)
        w.frame_engine_seen.append(AppResources.async_model_pool)
        w.reads.append(region)
        if w.raises is not None:
            raise w.raises
        return w.reading

    async def keys(_photo: object, cuts: list[Any]) -> list[str]:
        w.cut_asked.extend(c.box for c in cuts)
        return [f'k{i}' for i in range(len(cuts))]

    async def marked(*_a: object) -> bool:
        return True

    for name, fake in {
        'bound_job_project': bound,
        'active_region_profile': profile,
        'project_mode': mode,
        'filter_where': where,
        'open_run': open_run,
        'finish_run': finish_run,
        'readable_boxes_page': page,
        'boxes_unchanged': unchanged,
        'lock_items': lock,
        'apply': apply,
        'fold_context': fold,
        'get_or_create_analyser': analyser,
        'read_region_text': read,
    }.items():
        monkeypatch.setattr(job, name, fake)
    monkeypatch.setattr(job, 'text_admitted', lambda *_a, **_k: True)
    monkeypatch.setattr(job, 'region_text_marked', marked)
    monkeypatch.setattr(job, 'region_text_rules', lambda _p: _NoRules())
    monkeypatch.setattr(item_cuts, 'crop_store_keys', keys)
    monkeypatch.setattr(item_cuts, 'derived_bytes', lambda _key: b'jpeg')
    monkeypatch.setattr(AppResources, 'frame_engine_pool', None)
    monkeypatch.setattr(AppResources, 'async_model_pool', None)
    return w


class _NoRules:
    def invalid_reason(self, _text: str | None) -> str | None:
        return None


def _rows(w: _World) -> list[dict[str, Any]]:
    return [row for call in w.applied for row in call['rows']]


@pytest.mark.asyncio
async def test_a_validated_sets_stored_box_is_read_and_only_a_reading_is_written(
    world: _World,
) -> None:
    world.pages = [_page(_item(_box()))]
    ctx = _Ctx()

    counts = await job.run_reread_job(fake_job_context(ctx))

    [row] = _rows(world)
    assert (row['item_key'], row['box_id'], row['reader'], row['text']) == (
        1,
        'box-1',
        'ocr',
        CANARY,
    )
    assert row['analyser_id'] == 7
    assert row['run_id'] == RUN
    assert 'analyser' not in row
    assert isinstance(counts, dict)
    assert (counts['boxes_read'], counts['confident'], counts['items']) == (1, 1, 1)
    assert world.finished == [counts]
    assert world.opened[0]['trigger'] == 'reread'
    assert world.opened[0]['job_id'] == ctx.job_id


@pytest.mark.asyncio
async def test_the_reread_job_runs_with_an_empty_filter(world: _World) -> None:
    """A re-read of the whole library (an empty filter) pages every item; it is not refused."""
    world.pages = [_page(_item(_box()))]

    counts = await job.run_reread_job(fake_job_context(_Ctx(params={'filter': None})))

    assert counts != {'skipped': 1}
    assert isinstance(counts, dict)
    assert counts['items'] == 1


@pytest.mark.asyncio
async def test_the_job_never_asks_the_region_stage_for_anything(world: _World) -> None:
    for name in ('requeue_cohort', 'RegionCohort', '_COHORT'):
        assert not hasattr(job, name)


@pytest.mark.asyncio
async def test_typed_and_claim_only_boxes_are_counted_and_not_read(world: _World) -> None:
    world.pages = [_page(typed=2, claim_only=3, seen=5)]
    world.pages[0] = ReadPage((), 5, 9, 2, 3)

    counts = await job.run_reread_job(fake_job_context(_Ctx()))

    assert isinstance(counts, dict)
    assert (counts['typed_skipped'], counts['claim_only'], counts['boxes_read']) == (2, 3, 0)
    assert world.reads == []
    assert world.applied == []


@pytest.mark.asyncio
async def test_a_box_that_changed_between_the_read_and_the_write_is_not_written(
    world: _World,
) -> None:
    world.pages = [_page(_item(_box(1), _box(2)))]
    world.still = {(1, 'box-2')}

    counts = await job.run_reread_job(fake_job_context(_Ctx()))

    assert isinstance(counts, dict)
    assert [r['box_id'] for r in _rows(world)] == ['box-2']
    assert (counts['changed_skipped'], counts['boxes_read']) == (1, 1)
    assert world.locked == [[1]]


@pytest.mark.asyncio
async def test_a_reading_with_no_valid_text_writes_no_row_and_counts_none(world: _World) -> None:
    world.reading = SimpleNamespace(text=None, raw='', confidence=None, char_min=None)
    world.pages = [_page(_item(_box()))]

    counts = await job.run_reread_job(fake_job_context(_Ctx()))

    assert isinstance(counts, dict)
    assert world.applied == []
    assert (counts['none'], counts['boxes_read']) == (1, 1)


@pytest.mark.asyncio
async def test_a_cut_that_cannot_be_made_counts_unreadable(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def nothing(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr(job, 'read_region_text', nothing)
    world.pages = [_page(_item(_box()))]

    counts = await job.run_reread_job(fake_job_context(_Ctx()))

    assert isinstance(counts, dict)
    assert (counts['unreadable'], counts['boxes_read']) == (1, 0)
    assert world.applied == []


@pytest.mark.asyncio
@pytest.mark.parametrize('outage', [OcrUnavailableError('engine down'), DerivedBusyError('busy')])
async def test_an_engine_outage_fails_the_job_instead_of_finishing_with_no_reads(
    world: _World, outage: Exception
) -> None:
    world.pages = [_page(_item(_box()))]
    world.raises = outage

    with pytest.raises(type(outage)):
        await job.run_reread_job(fake_job_context(_Ctx()))

    assert world.finished == []
    assert world.applied == []
    assert AppResources.frame_engine_pool is None


@pytest.mark.asyncio
async def test_the_job_sets_the_engine_pool_for_its_reads_and_resets_it(world: _World) -> None:
    world.pages = [_page(_item(_box()))]
    ctx = _Ctx()

    await job.run_reread_job(fake_job_context(ctx))

    assert world.pool_seen == [ctx.pool]
    assert world.frame_engine_seen == [ctx.frame_engine], (
        'the job loads models through its own model pool'
    )
    assert AppResources.frame_engine_pool is None
    assert AppResources.async_model_pool is None


@pytest.mark.asyncio
async def test_a_profile_that_reads_no_text_is_refused(world: _World) -> None:
    world.profile = DetectionProfile(name='t', text_reader='none')
    world.pages = [_page(_item(_box()))]

    assert await job.run_reread_job(fake_job_context(_Ctx())) == {'skipped': 1}
    assert world.opened == []


@pytest.mark.asyncio
async def test_a_filter_with_text_is_refused(world: _World) -> None:
    ctx = _Ctx(params={'filter': {'region_text': CANARY}})
    assert await job.run_reread_job(fake_job_context(ctx)) == {'skipped': 1}
    assert world.opened == []


@pytest.mark.asyncio
async def test_the_box_is_cut_where_it_is_in_the_photo(world: _World) -> None:
    """Item (0.2, 0.2, 0.6, 0.8) and stored box (0.3, 0.5, 0.5, 0.8): the reader's region is in the
    item crop's frame and the engine cut is the stored box again."""
    world.pages = [_page(_item(_box()))]

    await job.run_reread_job(fake_job_context(_Ctx()))

    assert world.reads == [pytest.approx((0.25, 0.5, 0.75, 1.0))]
    assert world.cut_asked == [pytest.approx(BOX_BBOX)]


@pytest.mark.asyncio
async def test_a_slice_ends_with_a_checkpoint_and_the_next_delivery_adds_to_the_same_run(
    world: _World,
) -> None:
    world.pages = [_page(_item(_box(1, 1), key=1)), _page(_item(_box(1, 2), key=2))]
    first = _Ctx(slices_left=1)

    outcome = await job.run_reread_job(fake_job_context(first))

    assert isinstance(outcome, Yield)
    assert world.finished == []
    saved = first.checkpoints[-1]
    assert (saved['run_id'], saved['after'], saved['counts']['boxes_read']) == (str(RUN), 1, 1)

    second = _Ctx(resume_from=saved)
    counts = await job.run_reread_job(fake_job_context(second))

    assert len(world.opened) == 1
    assert isinstance(counts, dict)
    assert (counts['boxes_read'], counts['items']) == (2, 2)
    assert world.finished == [counts]


@pytest.mark.asyncio
async def test_a_delivery_that_fails_before_its_first_page_leaves_the_run_in_the_checkpoint(
    world: _World,
) -> None:
    world.pages = [_page(_item(_box()))]
    world.raises = OcrUnavailableError('down')
    first = _Ctx()
    with pytest.raises(OcrUnavailableError):
        await job.run_reread_job(fake_job_context(first))
    assert first.checkpoints[0]['run_id'] == str(RUN)

    world.raises = None
    await job.run_reread_job(fake_job_context(_Ctx(resume_from=first.checkpoints[0])))

    assert len(world.opened) == 1


@pytest.mark.asyncio
async def test_a_pause_or_a_cancel_does_not_close_the_run(world: _World) -> None:
    world.pages = [_page(_item(_box()))]
    assert isinstance(await job.run_reread_job(fake_job_context(_Ctx(pause=True))), Paused)
    cancelled = await job.run_reread_job(fake_job_context(_Ctx(cancel=True)))
    assert isinstance(cancelled, JobResult)
    assert cancelled.result is not None
    assert cancelled.result['cancelled'] is True
    assert world.finished == []


PAIR_PROFILE = DetectionProfile(
    name='pair',
    text_crop_margin=0.0,
    text_reader='ocr',
    text_recognizer='pair',
    text_line_reader_model='line_model',
    text_line_reader_version='2',
    ocr_rec_model='rec_model',
    ocr_rec_version='7',
)


def _read_as(text: str | None) -> Any:
    return SimpleNamespace(text=text, raw=text or '', confidence=0.9, char_min=0.8)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('ocr_text', 'tier', 'agreement'),
    [(CANARY, 'confident', 'agree'), ('CANARYAAAA07', 'partial', 'disagree')],
)
async def test_a_pair_profile_stores_a_row_for_each_reader(
    world: _World, ocr_text: str, tier: str, agreement: str
) -> None:
    world.profile = PAIR_PROFILE
    world.reading = PairReading(_read_as(CANARY), _read_as(ocr_text))
    world.pages = [_page(_item(_box()))]

    counts = await job.run_reread_job(fake_job_context(_Ctx()))

    rows = {r['reader']: r for r in _rows(world)}
    assert set(rows) == {'line_reader', 'ocr'}
    assert (rows['line_reader']['text'], rows['ocr']['text']) == (CANARY, ocr_text)
    assert rows['line_reader']['tier'] == tier
    assert all(r['box_id'] == 'box-1' and r['run_id'] == RUN for r in rows.values())
    assert isinstance(counts, dict)
    assert (counts['boxes_read'], counts[tier]) == (1, 1), agreement


@pytest.mark.asyncio
async def test_a_pair_profile_whose_line_reader_is_missing_stores_the_ocr_row_alone(
    world: _World,
) -> None:
    world.profile = PAIR_PROFILE
    world.reading = PairReading(None, _read_as(CANARY))
    world.pages = [_page(_item(_box()))]

    await job.run_reread_job(fake_job_context(_Ctx()))

    assert [(r['reader'], r['tier']) for r in _rows(world)] == [('ocr', 'partial')]


@pytest.mark.asyncio
async def test_a_single_reader_profile_still_stores_one_ocr_row(world: _World) -> None:
    world.pages = [_page(_item(_box()))]

    await job.run_reread_job(fake_job_context(_Ctx()))

    assert [r['reader'] for r in _rows(world)] == ['ocr']


@pytest.mark.asyncio
async def test_the_job_reads_with_the_models_that_were_off_when_it_began(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_models_off(monkeypatch, 'plate_reader')
    world.profile = PAIR_PROFILE
    world.pages = [_page(_item(_box()))]

    await job.run_reread_job(fake_job_context(_Ctx()))

    assert world.off_seen == [frozenset({'plate_reader'})]

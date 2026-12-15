"""The tails of ``ingest_one`` and ``ingest_batch`` hand the stored photos to the open-vocabulary pass."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.domain.content_ref import PhotoFile
from src.services.curation import ingest
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from tests._fake_args import fake_as


def _service(*, stage_on: bool = True) -> CurationIngestService:
    svc = object.__new__(CurationIngestService)
    svc.recipe = cast(
        'Any', SimpleNamespace(stage=lambda stage: stage == 'open_vocab' and stage_on)
    )
    return svc


@pytest.fixture
def resent() -> list[tuple[list[str], str | None]]:
    """What each call of the pass was given as ``resent`` and ``run_id``."""
    return []


@pytest.fixture
def scheduled(
    monkeypatch: pytest.MonkeyPatch, resent: list[tuple[list[str], str | None]]
) -> list[list[str]]:
    calls: list[list[str]] = []

    async def schedule(
        image_ids: list[str], *, stage_on: bool, resent: Any = (), run_id: str | None = None
    ) -> bool:
        assert stage_on is True
        calls.append(list(image_ids))
        resent_calls.append((list(resent), run_id))
        return True

    resent_calls = resent

    monkeypatch.setattr(ingest, 'schedule_open_vocab_after_ingest', schedule)
    return calls


@pytest.mark.asyncio
async def test_ingest_one_schedules_a_stored_photo(
    scheduled: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def photos(_self: Any, _jobs: Any) -> list[IngestResult]:
        return [IngestResult(status='success', image_id='a' * 32)]

    monkeypatch.setattr(CurationIngestService, 'ingest_photos', photos)
    await _service().ingest_one(fake_as(PhotoFile, object()), 'x.jpg')
    assert scheduled == [['a' * 32]]


@pytest.mark.asyncio
async def test_the_tails_hand_the_stage_of_the_choice_to_the_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pass is told whether this ingest's choice runs ``open_vocab`` (it marks ``pending`` or ``stage_off``)."""
    told: list[bool] = []

    async def schedule(image_ids: list[str], *, stage_on: bool, **_k: Any) -> bool:
        told.append(stage_on)
        return False

    async def photos(_self: Any, _jobs: Any) -> list[IngestResult]:
        return [IngestResult(status='success', image_id='a' * 32)]

    monkeypatch.setattr(ingest, 'schedule_open_vocab_after_ingest', schedule)
    monkeypatch.setattr(CurationIngestService, 'ingest_photos', photos)
    await _service(stage_on=True).ingest_one(fake_as(PhotoFile, object()), 'x.jpg')
    await _service(stage_on=False).ingest_one(fake_as(PhotoFile, object()), 'x.jpg')
    assert told == [True, False]


@pytest.mark.asyncio
async def test_ingest_one_schedules_nothing_for_a_duplicate(
    scheduled: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def photos(_self: Any, _jobs: Any) -> list[IngestResult]:
        return [IngestResult(status='duplicate', image_id='a' * 32)]

    monkeypatch.setattr(CurationIngestService, 'ingest_photos', photos)
    await _service().ingest_one(fake_as(PhotoFile, object()), 'x.jpg')
    assert scheduled == []


@pytest.mark.asyncio
async def test_ingest_batch_schedules_each_stored_photo_once(
    scheduled: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    results = [
        IngestResult(status='success', image_id='b' * 32),
        IngestResult(status='success', image_id='a' * 32),
        IngestResult(status='duplicate', image_id='c' * 32),
        IngestResult(status='failed', image_id=''),
    ]

    async def batch(*_a: Any, **_k: Any) -> BatchIngestResult:
        return BatchIngestResult(status='partial', summary=IngestSummary(total=4), results=results)

    from src.services.curation import ingest_batch

    monkeypatch.setattr(ingest_batch, 'run_ingest_batch', batch)
    await _service().ingest_batch([], [])
    assert scheduled == [['a' * 32, 'b' * 32]]


@pytest.mark.asyncio
async def test_a_batch_of_a_run_hands_its_duplicate_answers_to_the_pass_as_resent(
    scheduled: list[list[str]],
    resent: list[tuple[list[str], str | None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request killed after its commit never scheduled its photos; the run sends the batch again
    and the route answers ``duplicate`` for them."""

    async def batch(*_a: Any, **_k: Any) -> BatchIngestResult:
        results = [
            IngestResult(status='success', image_id='a' * 32),
            IngestResult(status='duplicate', image_id='c' * 32),
            IngestResult(status='duplicate', image_id='c' * 32),
            IngestResult(status='failed', image_id=''),
        ]
        return BatchIngestResult(status='partial', summary=IngestSummary(total=4), results=results)

    from src.services.curation import ingest_batch

    monkeypatch.setattr(ingest_batch, 'run_ingest_batch', batch)
    await _service().ingest_batch([], [], ingest_run_id='run-1')
    assert scheduled == [['a' * 32]]
    assert resent == [(['c' * 32], 'run-1')]


class _Tx:
    async def __aenter__(self) -> _Tx:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The pass over fakes: an active set that runs on ingest, the photos of the run without an
    entry, and what is marked pending."""
    from src.services.curation import open_vocab_ingest as module

    state: dict[str, Any] = {'active': True, 'unqueued': ['d' * 32], 'asked': [], 'marked': []}

    async def active() -> Any:
        return (SimpleNamespace(), 1) if state['active'] else None

    async def without_entry(_session: Any, _project: Any, run: str, ids: Any, *, kind: str) -> Any:
        state['asked'].append((run, list(ids), kind))
        return state['unqueued']

    async def mark(ids: list[str], _origin: Any, st: str, reason: str | None = None) -> None:
        state['marked'].append(list(ids))
        state.setdefault('states', []).append((st, reason))

    async def drain() -> bool:
        return True

    monkeypatch.setattr(module, 'current_active_set', active)
    monkeypatch.setattr(module, 'current_project_id', lambda: 'project')
    monkeypatch.setattr(module, 'async_session_factory', lambda: lambda: _Tx())
    monkeypatch.setattr(module, 'project_tx', lambda *_a: _Tx())
    monkeypatch.setattr(module, 'run_photos_without_ledger', without_entry)
    monkeypatch.setattr(module, 'open_vocab_origin', lambda *_a: None)
    monkeypatch.setattr(module, '_mark', mark)
    monkeypatch.setattr(module, 'start_drain', drain)
    return state


@pytest.mark.asyncio
async def test_the_pass_queues_the_runs_resent_photos_that_have_no_entry(
    world: dict[str, Any],
) -> None:
    from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest

    done = await schedule_open_vocab_after_ingest(
        ['a' * 32], stage_on=True, resent=['c' * 32, 'd' * 32], run_id='run-1'
    )
    assert done is True
    assert world['asked'] == [('run-1', ['c' * 32, 'd' * 32], 'open_vocab')]
    assert world['marked'] == [['a' * 32, 'd' * 32]]


@pytest.mark.asyncio
async def test_resent_photos_without_a_run_are_real_duplicates_and_queue_nothing(
    world: dict[str, Any],
) -> None:
    from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest

    assert (
        await schedule_open_vocab_after_ingest([], stage_on=True, resent=['c' * 32], run_id=None)
        is False
    )
    assert world['asked'] == []
    assert world['marked'] == []


@pytest.mark.asyncio
async def test_resent_photos_the_run_has_already_queued_queue_nothing_again(
    world: dict[str, Any],
) -> None:
    from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest

    world['unqueued'] = []
    assert (
        await schedule_open_vocab_after_ingest([], stage_on=True, resent=['c' * 32], run_id='run-1')
        is False
    )
    assert world['marked'] == []


@pytest.mark.asyncio
async def test_a_project_with_the_stage_on_marks_new_photos_pending_and_starts_the_drain(
    world: dict[str, Any],
) -> None:
    """Red on the code that read ``run_on_ingest`` of the set: the set says nothing now, the stage does."""
    from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest

    assert await schedule_open_vocab_after_ingest(['a' * 32], stage_on=True) is True
    assert world['marked'] == [['a' * 32]]
    assert world['states'] == [('pending', None)]


@pytest.mark.asyncio
async def test_a_project_with_the_stage_off_marks_new_photos_stage_off_and_starts_nothing(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation import open_vocab_ingest as module
    from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest

    started: list[bool] = []

    async def drain() -> bool:
        started.append(True)
        return True

    monkeypatch.setattr(module, 'start_drain', drain)
    assert await schedule_open_vocab_after_ingest(['a' * 32], stage_on=False) is False
    assert world['marked'] == [['a' * 32]]
    assert world['states'] == [('skipped', 'stage_off')]
    assert started == []


@pytest.mark.asyncio
async def test_no_active_set_marks_nothing_whatever_the_stage_says(world: dict[str, Any]) -> None:
    from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest

    world['active'] = False
    assert await schedule_open_vocab_after_ingest(['a' * 32], stage_on=True) is False
    assert world['marked'] == []

"""The ``expressions`` and ``focus`` reprocess scopes beside the older ones (plan 17 section 3.5): the selector of photos
with no ledger row (``analysis_absent``, which ``classify`` takes too), where the scopes run, the plan of ``focus``,
and the backfill requests. Offline; the statements are ``tests/db/test_absent_analysis_plans.py``."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.db.repos import pending_analysis
from src.domain.staged_analysis import LEDGER_KIND
from src.services.curation import reprocess_analysis as ra, reprocess_targets
from src.services.curation.processing_backfill import backfill_steps
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)
from src.services.curation.reprocess_targets import ReprocessTargetsError, validate_targets


PROJECT = uuid.uuid4()


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield None

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(reprocess_targets, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(reprocess_targets, 'project_tx', tx)
    monkeypatch.setattr(reprocess_targets, 'current_project_id', lambda: PROJECT)


def test_the_scopes_have_their_ledger_kinds() -> None:
    assert LEDGER_KIND['expressions'] == 'face_expressions'
    assert LEDGER_KIND['focus'] == 'focus_grid'


def test_a_filter_of_absent_analysis_is_an_image_selector_that_takes_a_limit() -> None:
    absent = ReprocessFilter(analysis_absent=['expressions'])
    assert reprocess_targets.has_image_selector(absent)
    assert not absent.is_empty()
    assert validate_targets(ReprocessTargets(filter=absent, limit=500)) == 'filter'
    with pytest.raises(ReprocessTargetsError, match='limit'):
        validate_targets(ReprocessTargets(filter=ReprocessFilter(all_images=True), limit=5))


def test_only_the_two_new_analyses_can_be_absent() -> None:
    with pytest.raises(ValidationError):
        ReprocessFilter(analysis_absent=['faces'])


def test_the_classify_backfill_also_asks_for_the_photos_stored_before_the_stage_existed() -> None:
    [step] = backfill_steps(['classify'], 'workspace')
    assert step.suggested_reprocess is not None
    selected = step.suggested_reprocess.targets.filter
    assert selected is not None
    assert (selected.analysis_pending, selected.analysis_skipped, selected.analysis_absent) == (
        ['classify'],
        ['classify'],
        ['classify'],
    )


@pytest.mark.asyncio
async def test_a_photo_with_no_classifier_row_is_selected_and_still_waits_for_the_run(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    asked: list[str] = []

    async def absent_page(_s: Any, _p: Any, kind: str, *, after: int, limit: int) -> list:
        asked.append(kind)
        return [SimpleNamespace(photo_key=5, image_id='i5', storage_key='k')] if after < 5 else []

    monkeypatch.setattr(reprocess_targets, 'photos_absent', absent_page)
    photos = await reprocess_targets.photos_for_filter(
        ReprocessFilter(analysis_absent=['classify'])
    )
    assert ([p.photo_key for p in photos], asked) == ([5], ['classifier'])

    read: list[str] = []

    async def among(_s: Any, _p: Any, kind: str, keys: Any) -> set[int]:
        read.append(kind)
        return set(keys)

    monkeypatch.setattr(pending_analysis, 'waiting_or_absent_among', among)
    none: Any = None
    assert await pending_analysis.waiting_among(none, PROJECT, 'classifier', [5]) == {5}
    assert read == ['classifier']


def test_the_scopes_are_valid_in_a_request() -> None:
    request = ReprocessRequest(
        targets=ReprocessTargets(
            filter=ReprocessFilter(
                analysis_skipped=['expressions'], analysis_absent=['expressions', 'focus']
            )
        ),
        scopes=['expressions', 'focus'],
    )
    assert request.scopes == ['expressions', 'focus']


@pytest.mark.asyncio
async def test_absent_photos_are_read_by_their_own_page_beside_the_stage_off_ones(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    absent: list[str] = []
    stage_off: list[str] = []

    async def absent_page(_s: Any, _p: Any, kind: str, *, after: int, limit: int) -> list:
        absent.append(kind)
        return [SimpleNamespace(photo_key=5, image_id='i5', storage_key='k')] if after < 5 else []

    async def off_page(_s: Any, _p: Any, kind: str, *, after: int, limit: int) -> list:
        stage_off.append(kind)
        return [SimpleNamespace(photo_key=2, image_id='i2', storage_key='k')] if after < 2 else []

    monkeypatch.setattr(reprocess_targets, 'photos_absent', absent_page)
    monkeypatch.setattr(reprocess_targets, 'photos_stage_off', off_page)
    photos = await reprocess_targets.photos_for_filter(
        ReprocessFilter(analysis_skipped=['expressions'], analysis_absent=['expressions'])
    )
    assert [p.photo_key for p in photos] == [2, 5]
    assert absent == ['face_expressions']
    assert stage_off == ['face_expressions']


def test_the_focus_scope_runs_the_signals_branch_and_the_expressions_scope_has_no_plan_here() -> (
    None
):
    assert ra.engine_plan('focus').branches == ('signals',)
    with pytest.raises(ValueError, match='stored faces'):
        ra.engine_plan('expressions')


@pytest.mark.asyncio
async def test_the_expressions_scope_is_refused_while_face_recognition_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def values(_project: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(ra, 'is_library', lambda: True)
    monkeypatch.setattr(ra, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(ra, 'library_values', values)
    monkeypatch.setattr(ra, 'off_sentence', lambda _v: 'Face recognition is off.')
    with pytest.raises(ReprocessTargetsError, match='off'):
        await ra.require_library_for(['expressions'])
    await ra.require_library_for(['focus'])


@pytest.mark.asyncio
async def test_the_scopes_are_refused_in_a_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ra, 'is_library', lambda: False)
    for scope in ('expressions', 'focus'):
        with pytest.raises(ReprocessTargetsError, match='library'):
            await ra.require_library_for([scope])


@pytest.mark.asyncio
async def test_the_expressions_chunk_goes_to_its_own_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.reprocess_models import ReprocessScopeResult

    seen: list[Any] = []

    async def chunk(_service: Any, photos: Any, _res: Any) -> None:
        seen.append(photos)

    monkeypatch.setattr(ra, 'analyse_expressions', chunk)
    service: Any = object()
    photos: Any = [1, 2]
    await ra.analyse_chunk(
        service, 'expressions', photos, ReprocessScopeResult(scope='expressions')
    )
    assert seen == [[1, 2]]


def test_the_backfill_of_the_blink_stage_reads_the_skipped_and_the_absent_photos() -> None:
    [step] = backfill_steps(['expressions'], 'library')
    assert step.suggested_reprocess is not None
    assert step.suggested_reprocess.scopes == ['expressions']
    flt = step.suggested_reprocess.targets.filter
    assert (flt.analysis_skipped, flt.analysis_absent) == (['expressions'], ['expressions'])


def test_the_backfill_of_the_signals_stage_carries_the_focus_map_of_the_photos_measured_before() -> (
    None
):
    [step] = backfill_steps(['signals'], 'library')
    assert step.suggested_reprocess is not None
    assert step.suggested_reprocess.scopes == ['signals', 'focus']
    flt = step.suggested_reprocess.targets.filter
    assert (flt.analysis_skipped, flt.analysis_absent) == (['signals'], ['focus'])
    request = ReprocessRequest.model_validate(step.suggested_reprocess.model_dump())
    assert request.scopes == ['signals', 'focus']

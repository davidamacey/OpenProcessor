"""A requeue puts region results back to pending on the record (slice S8d, step 2).

Offline, on seams: the repositories a requeue calls are replaced by a recording world, so each test
reads what the requeue asked of them. The statements are ``tests/db/test_rerun_restores_state.py`` and
``tests/db/test_rerun_plans.py``; the poll that picks the pending items up is
``tests/db/test_region_poll.py``.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.config import RegionStatus
from src.db.queries.item_filter import FilterSql
from src.db.repos import rerun_writes
from src.db.repos.rerun_reads import RegionCohort, StoredPhoto
from src.services.curation import region_requeue as svc
from src.services.curation.assist import segment


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
FAILED, PENDING = RegionStatus.DETECTION_FAILED, RegionStatus.PENDING_DETECTION


class _Session:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Tx:
    def __init__(self, _session: Any, _project: Any) -> None: ...

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


class World:
    """The record as a requeue sees it: item key to ``(status, region set locked)``."""

    def __init__(self, items: dict[int, tuple[str | None, bool]]) -> None:
        self.items = items
        self.calls: list[tuple[str, Any]] = []
        self.rejected: set[int] = set(items)
        """The items that have a box a re-verify can propose again."""

    async def lock_items(self, _s: Any, keys: Any) -> list[int]:
        self.calls.append(('lock', sorted(keys)))
        return sorted(k for k in keys if k in self.items)

    async def region_state_of_items(self, _s: Any, keys: Any) -> dict[int, tuple[str | None, bool]]:
        return {k: self.items[k] for k in keys}

    async def repropose(self, _s: Any, keys: Any) -> list[int]:
        self.calls.append(('repropose', list(keys)))
        return [k for k in keys if k in self.rejected]

    async def reset(self, _s: Any, _p: Any, keys: Any, analyser: int, *, status: Any) -> int:
        self.calls.append(('reset', (list(keys), analyser, status)))
        return len(keys)

    async def photos(self, _s: Any, keys: Any) -> list[StoredPhoto]:
        return [StoredPhoto(100 + k, f'{k:032x}', 'source/a.jpg') for k in keys]

    async def ledger(self, _s: Any, _p: Any, entries: Any) -> int:
        self.calls.append(('ledger', [(e.photo_key, e.kind, e.state) for e in entries]))
        return len(entries)

    async def apply(self, _s: Any, _p: Any, *, item_keys: Any, context: Any) -> None:
        self.calls.append(('apply', list(item_keys)))

    async def analyser(self, _s: Any, **kw: Any) -> int:
        self.calls.append(('analyser', (kw['kind'], kw['params']['requeue'])))
        return 7

    async def context(self, _s: Any, _p: Any) -> object:
        return object()

    def kinds(self) -> list[str]:
        return [name for name, _ in self.calls]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World({1: (FAILED.value, False), 2: (FAILED.value, True), 3: (None, False)})
    monkeypatch.setattr(svc, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(svc, 'project_tx', _Tx)
    monkeypatch.setattr(svc, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(svc, 'lock_items', w.lock_items)
    monkeypatch.setattr(svc, 'region_state_of_items', w.region_state_of_items)
    monkeypatch.setattr(svc, 'repropose_rejected_boxes', w.repropose)
    monkeypatch.setattr(svc, 'reset_region_results', w.reset)
    monkeypatch.setattr(svc, 'photos_of_items', w.photos)
    monkeypatch.setattr(svc, 'record_ledger', w.ledger)
    monkeypatch.setattr(svc, 'apply', w.apply)
    monkeypatch.setattr(svc, 'get_or_create_analyser', w.analyser)
    monkeypatch.setattr(svc, 'fold_context', w.context)
    return w


@pytest.mark.asyncio
async def test_a_requeue_resets_the_open_items_to_pending_under_a_new_analyser_and_refolds(
    world: World,
) -> None:
    totals = await svc.requeue_item_keys([1, 3], target=PENDING)

    assert (totals.updated, totals.skipped) == (2, 0)
    assert ('reset', ([1, 3], 7, PENDING)) in world.calls
    assert ('analyser', ('region_stage', 'pending_detection')) in world.calls
    assert ('apply', [1, 3]) in world.calls
    assert world.kinds().index('reset') < world.kinds().index('apply')


@pytest.mark.asyncio
async def test_a_validated_region_set_is_skipped_and_counted_never_reset(world: World) -> None:
    totals = await svc.requeue_item_keys([1, 2], target=PENDING)

    assert (totals.updated, totals.skipped) == (1, 1)
    assert [c for c in world.calls if c[0] == 'reset'] == [('reset', ([1], 7, PENDING))]


@pytest.mark.asyncio
async def test_an_item_whose_status_moved_since_the_selection_keeps_the_newer_write(
    world: World,
) -> None:
    world.items[1] = (RegionStatus.DETECTED.value, False)

    totals = await svc.requeue_item_keys([1, 3], target=PENDING, expected=FAILED.value)

    assert (totals.updated, totals.skipped) == (0, 2)
    assert 'reset' not in world.kinds()


@pytest.mark.asyncio
async def test_a_requeue_writes_each_photos_ledger_entry_as_pending(world: World) -> None:
    await svc.requeue_item_keys([1, 3], target=PENDING)

    assert ('ledger', [(101, 'region_stage', 'pending'), (103, 'region_stage', 'pending')]) in (
        world.calls
    )


@pytest.mark.asyncio
async def test_a_reverify_leaves_an_item_with_no_box_to_verify_untouched(world: World) -> None:
    world.rejected = {1}

    totals = await svc.requeue_item_keys(
        [1, 3], target=RegionStatus.PENDING_VERIFICATION, expected=svc.ANY_STATUS
    )

    assert (totals.updated, totals.skipped) == (1, 1)
    assert ('repropose', [1, 3]) in world.calls
    assert ('reset', ([1], 7, RegionStatus.PENDING_VERIFICATION)) in world.calls


@pytest.mark.asyncio
async def test_nothing_is_written_when_every_item_is_left_out(world: World) -> None:
    totals = await svc.requeue_item_keys([2], target=PENDING)

    assert totals.updated == 0
    assert world.kinds() == ['lock']


@pytest.mark.asyncio
async def test_a_cohort_walks_its_items_by_keyset_pages(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.items[3] = (FAILED.value, False)
    pages = {0: [1, 3], 3: []}
    seen: list[int] = []

    async def page(_s: Any, _p: Any, _where: Any, *, after: int, limit: int) -> list[int]:
        seen.append(after)
        return pages[after]

    monkeypatch.setattr(svc, 'cohort_keys_page', page)
    monkeypatch.setattr(svc, 'PAGE_SIZE', 2)
    cohort = RegionCohort(status=FAILED, target=PENDING)

    totals = await svc.requeue_cohort(cohort, FilterSql('', {}))

    assert totals.updated == 2
    assert seen == [0, 3]


def test_a_cohort_must_name_a_requeueable_status_and_a_pending_target() -> None:
    with pytest.raises(ValueError, match='not requeueable'):
        svc.check_cohort(RegionCohort(status=RegionStatus.DETECTED, target=PENDING))
    with pytest.raises(ValueError, match='not a pending status'):
        svc.check_cohort(RegionCohort(status=FAILED, target=RegionStatus.DETECTED))
    svc.check_cohort(
        RegionCohort(status=RegionStatus.DETECTED, target=PENDING, allow_detected=True)
    )


def test_the_reset_never_writes_detected_at() -> None:
    # an assist run's verify choice is spent when the item's region write is after the job's start
    assert 'detected_at' not in str(rerun_writes._RESET)
    assert 'ON CONFLICT (item_key)' in str(rerun_writes._RESET)


@pytest.mark.asyncio
async def test_the_assist_run_names_its_items_and_verify_choice_before_the_reset(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    ids = [f'{1:032x}', f'{3:032x}']

    async def add(_s: Any, job: uuid.UUID, item_ids: Any, verify: str) -> None:
        order.append(f'items:{job}:{verify}:{len(item_ids)}')

    async def keys(_ids: Any) -> list[int]:
        return [1, 3]

    monkeypatch.setattr(segment, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(segment, 'project_tx', _Tx)
    monkeypatch.setattr(segment, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(segment, 'add_run_items', add)
    monkeypatch.setattr(segment, '_item_keys', keys)

    async def reset(*args: Any, **kwargs: Any) -> int:
        order.append('reset')
        return await world.reset(*args, **kwargs)

    monkeypatch.setattr(svc, 'reset_region_results', reset)

    run = uuid.uuid4()
    queued = await segment.requeue_for_run(ids, run_id=str(run), verify='vlm')

    assert queued == 2
    assert order == [f'items:{run}:vlm:2', 'reset']

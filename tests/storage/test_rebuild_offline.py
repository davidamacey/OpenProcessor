"""``rebuild_states`` walks items in chunks, locks photos before items, and writes only what differs (15a 4.1).

The repositories are replaced by an in-memory record and an in-memory state table whose writer keeps the
contract of ``store_states`` (a row is written only when it differs; a fold with no identity deletes the
state). The real fold and the real ``apply`` run over them. The same walk against PostgreSQL, with the
statements' plans, is ``tests/db/test_fold_rebuild.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest

from src.config.job_kinds import KINDS
from src.db.repos.fold_load import LoadedItem
from src.db.repos.state import StoreOutcome
from src.domain.fold_state import FoldSettings
from src.domain.results import (
    DEFAULT_PRECEDENCE,
    DetectionResult,
    ItemInputs,
    ItemRow,
    RegistryClass,
    RegistrySnapshot,
)
from src.services.record import apply as apply_module, rebuild as rebuild_module
from src.services.record.apply import FoldContext
from src.services.record.rebuild import CHUNK_ITEMS, RebuildOutcome, rebuild_states
from src.tasks.runtime.context import Yield
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
T0 = datetime(2026, 1, 1, tzinfo=UTC)
CONTEXT = FoldContext(FoldSettings('primary', DEFAULT_PRECEDENCE), lambda _readings: None)


def _inputs(key: int, photo: int, *, analyser: int | None = 1) -> ItemInputs:
    detections = (
        ()
        if analyser is None
        else (
            DetectionResult(
                'detector', 'primary', '1', (0.1, 0.1, 0.1 + key * 1e-6, 0.5), T0,
                class_name='car', analyser_id=analyser,
            ),
        )
    )  # fmt: skip
    return ItemInputs(
        item=ItemRow(crop_id=f'{key:032x}', photo_key=photo, created_at=T0),
        frame=1,
        detections=detections,
    )


class World:
    """The record (inputs by item key), the state table, and a log of every call made."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, count: int, *, per_photo: int = 1) -> None:
        self.inputs = {k: _inputs(k, (k - 1) // per_photo + 1) for k in range(1, count + 1)}
        self.state: dict[int, Any] = {}
        self.calls: list[str] = []
        self.sessions = 0
        self.after: list[int] = []
        self.deleted: list[int] = []
        self.recounted: list[uuid.UUID] = []
        self.unresolved = 0
        self.waiting: list[tuple[int, str]] = []
        self.marked: list[list[tuple[int, str]]] = []
        for module, names in (
            (rebuild_module, ('item_keys_after', 'photo_keys_of_items', 'lock_photos')),
            (apply_module, ('photo_keys_of_items', 'item_keys_of_photos', 'lock_items')),
        ):
            for name in names:
                monkeypatch.setattr(module, name, getattr(self, name))
        monkeypatch.setattr(apply_module, 'load_item_inputs', self.load_item_inputs)
        monkeypatch.setattr(apply_module, 'load_registry', self.load_registry)
        monkeypatch.setattr(apply_module, 'store_states', self.store_states)

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[Any]:
        self.sessions += 1
        self.calls.append('begin')
        yield object()
        self.calls.append('commit')

    async def item_keys_after(
        self, _s: Any, after: int, limit: int, through_key: int | None = None
    ) -> list[int]:
        self.after.append(after)
        return [
            k
            for k in sorted(self.inputs)
            if k > after and (through_key is None or k <= through_key)
        ][:limit]

    async def photo_keys_of_items(self, _s: Any, keys: Any) -> list[int]:
        return sorted({self.inputs[k].item.photo_key for k in keys})

    async def item_keys_of_photos(self, _s: Any, photos: Any) -> list[int]:
        return sorted(k for k, i in self.inputs.items() if i.item.photo_key in set(photos))

    async def lock_photos(self, _s: Any, photos: Any) -> list[int]:
        self.calls.append('lock_photos')
        return sorted(set(photos))

    async def lock_items(self, _s: Any, keys: Any) -> list[int]:
        self.calls.append('lock_items')
        return sorted(k for k in set(keys) if k in self.inputs)

    async def load_item_inputs(self, _s: Any, keys: Any, *, text_consensus: Any) -> dict[int, Any]:
        return {k: LoadedItem(self.inputs[k], {}) for k in keys}

    async def load_registry(self, _s: Any, _p: Any) -> RegistrySnapshot:
        return RegistrySnapshot((RegistryClass(1, 'car'),))

    async def store_states(
        self, _s: Any, _p: Any, *, folds: Any = None, delete_items: Any = (), **_kw: Any
    ) -> StoreOutcome:
        self.calls.append('store_states')
        written = 0
        for key, fold in (folds or {}).items():
            if self.state.get(key) != fold.state:
                self.state[key] = fold.state
                written += 1
        for key in delete_items:
            written += self.state.pop(key, None) is not None
            self.deleted.append(key)
        return StoreOutcome(written, 0)


def run(world: World, **kwargs: Any) -> RebuildOutcome:
    return asyncio.run(
        asyncio.wait_for(rebuild_states(world.open_session, PROJECT, CONTEXT, **kwargs), 30)
    )


def test_the_chunk_is_a_thousand_items_and_each_chunk_is_one_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2500)
    out = run(world)
    assert CHUNK_ITEMS == 1000
    assert world.after == [0, 1000, 2000]  # keyset: each read starts above the last key
    assert world.sessions == 3
    assert (out.items_seen, out.last_key, out.finished, out.rows_written) == (
        2500,
        2500,
        True,
        2500,
    )


def test_photos_are_locked_before_items_in_every_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(monkeypatch, 1500)
    run(world)
    chunk = ['begin', 'lock_photos', 'lock_items', 'store_states', 'commit']
    assert world.calls == chunk * 2


def test_a_rebuild_over_a_state_that_is_right_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 30, per_photo=3)
    assert run(world).rows_written == 30
    assert run(world).rows_written == 0


def test_a_dropped_state_table_comes_back_the_same(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(monkeypatch, 30, per_photo=3)
    run(world)
    before = dict(world.state)
    world.state.clear()
    assert run(world).rows_written == 30
    assert world.state == before


def test_the_items_of_a_photo_that_straddles_a_chunk_are_ranked_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 1002, per_photo=3)  # photo 334 holds items 1000, 1001, 1002
    run(world)
    assert sorted(world.state[k].rank for k in (1000, 1001, 1002)) == [1, 2, 3]


def test_an_item_left_without_identity_loses_its_state(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(monkeypatch, 3)
    run(world)
    world.inputs[2] = _inputs(2, 2, analyser=None)  # its detection is gone, no claim holds it
    out = run(world)
    assert sorted(world.state) == [1, 3]
    assert world.deleted == [2]
    assert out.rows_written == 1


def test_a_stored_row_without_its_detector_is_rewritten_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2)
    run(world)
    assert [world.state[k].detector_analyser_id for k in (1, 2)] == [1, 1]
    world.state[1] = world.state[1].__class__(
        **{**vars(world.state[1]), 'detector_analyser_id': None}
    )
    out = run(world)
    assert out.rows_written == 1
    assert world.state[1].detector_analyser_id == 1


def test_the_walk_stops_at_a_chunk_boundary_and_resumes_at_the_next_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2500)
    done: list[RebuildOutcome] = []

    async def note(outcome: RebuildOutcome) -> None:
        done.append(outcome)

    first = run(world, stop=lambda: len(done) >= 1, on_chunk=note)
    assert (first.last_key, first.finished, first.items_seen) == (1000, False, 1000)
    assert [d.last_key for d in done] == [1000]
    world.after.clear()
    rest = run(world, after_key=first.last_key)
    assert world.after == [1000, 2000]
    assert (rest.items_seen, rest.last_key, rest.finished) == (1500, 2500, True)
    assert len(world.state) == 2500


def test_an_upper_key_bound_ends_the_walk_at_that_key_inclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2500)
    out = run(world, after_key=500, through_key=1700)
    assert world.after == [500, 1500]
    assert (out.items_seen, out.last_key, out.finished) == (1200, 1700, True)
    assert sorted(world.state) == list(range(501, 1701))


def test_two_key_ranges_rebuild_what_one_walk_does(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(monkeypatch, 2500)
    low, high = run(world, through_key=1234), run(world, after_key=1234)
    assert (low.items_seen, high.items_seen) == (1234, 1266)
    assert sorted(world.state) == list(range(1, 2501))


def test_a_bound_at_or_below_the_start_walks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(monkeypatch, 100)
    out = run(world, after_key=50, through_key=50)
    assert (out.items_seen, out.last_key, out.finished) == (0, 50, True)
    assert world.state == {}


class FakeJob:
    """The part of ``JobContext`` the job body reads."""

    def __init__(self, world: World, *, resume_from: Any = None, pause_after: int | None = None):
        self.project_id = PROJECT
        self.resume_from = resume_from
        self.session = world.open_session
        self.checkpoints: list[Any] = []
        self.progress_calls: list[tuple[int, Any]] = []
        self._pause_after = pause_after

    def cancelled(self) -> bool:
        return False

    def paused(self) -> bool:
        return self._pause_after is not None and len(self.checkpoints) >= self._pause_after

    def slice_due(self) -> bool:
        return False

    async def checkpoint(self, cursor: Any) -> None:
        self.checkpoints.append(cursor)

    async def progress(self, done: int, total: Any = None, *_a: Any, **_k: Any) -> None:
        self.progress_calls.append((done, total))


def run_job(world: World, job: FakeJob, monkeypatch: pytest.MonkeyPatch) -> Any:
    built: list[uuid.UUID] = []

    async def fold_context(_session: Any, project: uuid.UUID) -> FoldContext:
        built.append(project)
        return CONTEXT

    async def rebuild_person_counts(_session: Any, project: uuid.UUID) -> int:
        world.recounted.append(project)
        return 0

    async def count_unresolved(_session: Any, _project: uuid.UUID) -> int:
        return world.unresolved

    async def unrebuilt_repairs(_session: Any, _project: uuid.UUID) -> list[tuple[int, str]]:
        return list(world.waiting)

    async def mark_rebuilt(_session: Any, _project: uuid.UUID, names: Any) -> None:
        world.marked.append(list(names))

    former = rebuild_module.class_former_names
    monkeypatch.setattr(former, 'unrebuilt_repairs', unrebuilt_repairs)
    monkeypatch.setattr(former, 'mark_rebuilt', mark_rebuilt)
    monkeypatch.setattr(rebuild_module, 'fold_context', fold_context)
    monkeypatch.setattr(rebuild_module, 'rebuild_person_counts', rebuild_person_counts)
    monkeypatch.setattr(rebuild_module, 'count_unresolved', count_unresolved)
    result = asyncio.run(asyncio.wait_for(rebuild_module.run(fake_job_context(job)), 30))
    assert built == [PROJECT]  # the context is built once per job
    return result


def test_the_job_checkpoints_each_chunk_and_reports_the_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2500)
    world.unresolved = 7
    job = FakeJob(world)
    result = run_job(world, job, monkeypatch)
    assert [c['after'] for c in job.checkpoints] == [1000, 2000, 2500]
    assert result.result == {'rows_written': 2500, 'items_seen': 2500, 'class_unresolved': 7}
    assert world.recounted == [PROJECT]  # the persons' photo counts are recounted once, at the end


def test_a_paused_job_resumes_above_its_checkpoint_and_keeps_its_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2500)
    first = FakeJob(world, pause_after=1)
    paused = run_job(world, first, monkeypatch)
    assert isinstance(paused, rebuild_module.Paused)
    assert world.recounted == []  # a paused walk has not finished: nothing is recounted yet
    assert first.checkpoints == [
        {'after': 1000, 'repair_names': [], 'rows_written': 1000, 'items_seen': 1000}
    ]
    world.after.clear()
    second = FakeJob(world, resume_from=first.checkpoints[-1])
    result = run_job(world, second, monkeypatch)
    assert world.after == [1000, 2000]
    assert result.result == {'rows_written': 2500, 'items_seen': 2500, 'class_unresolved': 0}


CAR, WAGON = (1, 'car'), (2, 'wagon')


def test_a_finished_walk_marks_the_repaired_names_that_waited_when_it_began(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordedMeanwhile(FakeJob):
        async def checkpoint(self, cursor: Any) -> None:
            await super().checkpoint(cursor)
            world.waiting = [CAR, WAGON]  # recorded while the walk runs: its first chunk missed it

    world = World(monkeypatch, 2500)
    world.waiting = [CAR]
    run_job(world, RecordedMeanwhile(world), monkeypatch)
    assert world.marked == [[CAR]]


def test_a_paused_walk_marks_nothing_and_its_resume_marks_what_it_began_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2500)
    world.waiting = [CAR]
    first = FakeJob(world, pause_after=1)
    run_job(world, first, monkeypatch)
    assert world.marked == []
    world.after.clear()
    saved = {**first.checkpoints[-1], 'repair_names': [list(CAR)]}  # as the job row keeps JSON
    run_job(world, FakeJob(world, resume_from=saved), monkeypatch)
    assert (world.after[0], world.marked) == (1000, [[CAR]])


@pytest.mark.parametrize(
    ('waiting', 'begins_at', 'marked'),
    [([CAR], 0, [CAR]), ([], 1000, [])],
    ids=['names waiting: start over', 'none waiting: resume'],
)
def test_a_walk_another_version_began_is_started_over_only_when_names_wait(
    monkeypatch: pytest.MonkeyPatch,
    waiting: list[tuple[int, str]],
    begins_at: int,
    marked: list[tuple[int, str]],
) -> None:
    world = World(monkeypatch, 2500)
    world.waiting = waiting
    theirs = {'after': 1000, 'rows_written': 1000, 'items_seen': 1000}  # no 'repair_names'
    result = run_job(world, FakeJob(world, resume_from=theirs), monkeypatch)
    assert (world.after[0], world.marked) == (begins_at, [marked])
    assert result.result['items_seen'] == 2500


class OneChunkSlice(FakeJob):
    """One delivery whose ``slice_s`` has passed once it did one chunk."""

    def slice_due(self) -> bool:
        return bool(self.checkpoints)


def test_a_rebuild_that_needs_three_slices_yields_resumes_and_marks_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, 2500)
    world.waiting = [CAR]
    saved: Any = None
    results: list[Any] = []
    for _delivery in range(3):
        job = OneChunkSlice(world, resume_from=saved)
        results.append(run_job(world, job, monkeypatch))
        saved = json.loads(json.dumps(job.checkpoints[-1]))  # as the job row keeps it
    assert [type(r) for r in results[:2]] == [Yield, Yield]
    assert results[2].result == {'rows_written': 2500, 'items_seen': 2500, 'class_unresolved': 0}
    assert world.after == [0, 1000, 2000]  # no delivery walks a chunk again
    assert (world.marked, world.recounted) == ([[CAR]], [PROJECT])


def test_the_rebuild_kind_is_sliced_so_its_time_limit_ends_no_long_walk() -> None:
    kind = KINDS['fold_rebuild']
    assert kind.slice_s == 600
    assert kind.pausable
    assert kind.soft_limit_s > kind.slice_s

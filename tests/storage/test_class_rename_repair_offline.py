"""The repair of class renames made before former names were recorded: what counts as proof, how
the scan marks and resumes, and that the step never fails an upgrade. The statements themselves run
against PostgreSQL in ``tests/db/test_class_rename_repair.py``."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest

from src.services.classes import rename_repair


P = uuid.uuid4()
OTHER = uuid.uuid4()
Pair = rename_repair.repo.NamedPair
Stored = rename_repair.repo.StoredClass


def _class(class_id: int, name: str, *, merged_into: int | None = None, project: uuid.UUID = P):
    return Stored(project, class_id, name, name.lower(), merged_into, merged_into is not None)


def _pair(name: str, class_id: int, newest: int = 1, project: uuid.UUID = P):
    return Pair(project, name, class_id, newest)


def _proven(pairs: list, classes: list) -> tuple[list[tuple[int, str, str]], Any]:
    report = rename_repair.ScanReport()
    rows = rename_repair.proven_names(pairs, classes, report)
    return sorted((r.class_id, r.name_key, r.name) for r in rows), report


def test_a_stored_name_the_class_no_longer_has_is_recorded_as_the_newest_row_spells_it() -> None:
    rows, _ = _proven(
        [_pair('car', 1, 5), _pair(' Car ', 1, 9), _pair('CAR', 1, 2)], [_class(1, 'automobile')]
    )
    assert rows == [(1, 'car', 'Car')]


def test_a_name_the_class_still_has_in_any_spelling_is_no_rename() -> None:
    rows, report = _proven([_pair('Car', 1)], [_class(1, 'car')])
    assert (rows, report.merged, report.refused) == ([], 0, 0)


def test_a_reused_name_is_recorded_for_the_class_the_person_chose() -> None:
    rows, _ = _proven(
        [_pair('car', 1), _pair('car', 9)], [_class(1, 'automobile'), _class(9, 'car')]
    )
    assert rows == [(1, 'car', 'car')]


@pytest.mark.parametrize(
    'classes',
    [
        [_class(1, 'car', merged_into=2), _class(2, 'truck')],
        [_class(1, 'car', merged_into=2), _class(2, 'van', merged_into=3), _class(3, 'truck')],
    ],
    ids=['merged', 'merged twice'],
)
def test_a_pair_a_merge_explains_is_not_a_rename(classes: list) -> None:
    end = classes[-1].class_id
    rows, report = _proven([_pair('car', end)], classes)
    assert (rows, report.merged) == ([], 1)


@pytest.mark.parametrize(
    'pair',
    [_pair('car', 7), _pair('--', 1), _pair('x' * 201, 1), _pair('car', 1, project=OTHER)],
    ids=['no such class', 'no key', 'too long', 'the class of another project'],
)
def test_a_pair_that_proves_nothing_is_refused(pair: Any) -> None:
    rows, report = _proven([pair], [_class(1, 'automobile')])
    assert (rows, report.refused) == ([], 1)


class _Store:
    """The repository of the repair over dicts: claims and opinions by their range key."""

    def __init__(self, claims: dict[int, Any], opinions: dict[int, Any]) -> None:
        self.claims = claims
        self.opinions = opinions
        self.mark: dict[str, Any] | None = None
        self.recorded: dict[tuple, str] = {}
        self.classes = [_class(1, 'automobile'), _class(2, 'lorry')]
        self.reads: list[tuple[str, int, int]] = []
        self.limited = 0
        self.bumped: list[uuid.UUID] = []

    def read_mark(self, _conn: Any) -> dict[str, Any] | None:
        return None if self.mark is None else dict(self.mark)

    def write_mark(self, _conn: Any, value: dict[str, Any], *, by: str) -> None:
        self.mark = dict(value)

    def last_claim_id(self, _conn: Any) -> int:
        return max(self.claims, default=0)

    def last_opinion_item(self, _conn: Any) -> int:
        return max(self.opinions, default=0)

    def claim_pairs(self, _conn: Any, after: int, through: int) -> list:
        self.reads.append(('claims', after, through))
        return [p for k, p in self.claims.items() if after < k <= through]

    def opinion_pairs(self, _conn: Any, after: int, through: int, *, refused_via: str) -> list:
        assert refused_via == 'combined'
        self.reads.append(('opinions', after, through))
        return [p for k, p in self.opinions.items() if after < k <= through]

    def limit_waits(self, _conn: Any) -> None:
        self.limited += 1

    def bump_registries(self, _conn: Any, projects: list) -> None:
        self.bumped += projects

    def classes_of(self, _conn: Any, projects: list) -> list:
        return [c for c in self.classes if c.project_id in projects]

    def record_former_names(self, _conn: Any, rows: list) -> list:
        new = [r for r in rows if (r.project_id, r.class_id, r.name_key) not in self.recorded]
        self.recorded.update({(r.project_id, r.class_id, r.name_key): r.name for r in new})
        return [r.project_id for r in new]

    def repaired_projects(self, _conn: Any) -> list:
        return sorted({project for project, _, _ in self.recorded})


class _Conn:
    def begin(self) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()


CONN: Any = _Conn()


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> _Store:
    found = _Store(claims={1: _pair('car', 1), 5: _pair('car', 1)}, opinions={3: _pair('truck', 2)})
    for name in (
        'read_mark',
        'write_mark',
        'last_claim_id',
        'last_opinion_item',
        'claim_pairs',
        'opinion_pairs',
        'limit_waits',
        'bump_registries',
        'classes_of',
        'record_former_names',
        'repaired_projects',
    ):
        monkeypatch.setattr(rename_repair.repo, name, getattr(found, name))
    return found


def _mark(**over: Any) -> dict[str, Any]:
    return {'claims_after': 0, 'opinions_after': 0, 'passes_done': 0, 'refolds_queued': []} | over


def test_a_pass_reads_both_sources_in_ranges(store: _Store) -> None:
    report, done = rename_repair.scan(CONN, batch=2)
    assert done
    assert store.reads == [
        ('claims', 0, 2),
        ('claims', 2, 4),
        ('claims', 4, 5),
        ('opinions', 0, 2),
        ('opinions', 2, 3),
    ]
    assert store.mark == _mark(passes_done=1)
    assert (report.batches, dict(report.recorded)) == (5, {P: 2})
    assert store.recorded == {(P, 1, 'car'): 'car', (P, 2, 'truck'): 'truck'}
    assert store.limited == report.batches  # every range waits for a bounded time


def test_a_run_out_of_time_resumes_at_its_mark(store: _Store) -> None:
    times = iter([0.0, 0.0, 100.0])
    _, done = rename_repair.scan(CONN, batch=2, budget_s=10.0, clock=lambda: next(times))
    assert store.mark is not None
    assert (done, store.mark['claims_after'], store.mark['passes_done']) == (False, 2, 0)
    store.reads.clear()
    _, done = rename_repair.scan(CONN, batch=2)
    assert done
    assert store.reads[0] == ('claims', 2, 4)


def test_one_more_pass_records_a_rename_made_after_the_first_then_none_reads(
    store: _Store,
) -> None:
    """An old process may rename a class after the first pass read past it."""
    rename_repair.scan(CONN)
    store.claims[9] = _pair('wagon', 1)
    report, done = rename_repair.scan(CONN)
    assert (done, dict(report.recorded)) == (True, {P: 1})
    store.reads.clear()
    store.claims[12] = _pair('estate', 1)
    report, done = rename_repair.scan(CONN)
    assert (done, report.batches, store.reads) == (True, 0, [])


def test_a_new_name_asks_for_the_projects_rebuild_again_and_moves_its_registry(
    store: _Store,
) -> None:
    store.mark = _mark(claims_after=1, refolds_queued=[str(P), str(OTHER)])
    rename_repair.scan(CONN)
    assert store.mark['refolds_queued'] == [str(OTHER)]
    assert set(store.bumped) == {P}


def test_a_range_that_records_nothing_new_moves_no_registry(store: _Store) -> None:
    rename_repair.scan(CONN)
    store.bumped.clear()
    rename_repair.scan(CONN)
    assert store.bumped == []


def test_a_run_and_its_last_statement_end_inside_the_shortest_deadline_that_starts_it() -> None:
    helm_default_timeout_s = 300  # ``helm upgrade --timeout``; the chart's job allows 1800
    assert helm_default_timeout_s > rename_repair.BUDGET_S + rename_repair.repo.STATEMENT_LIMIT_S


def _wire(monkeypatch: pytest.MonkeyPatch) -> list[list[uuid.UUID]]:
    """The step without a database: the connection is a stub, the queued projects are kept."""
    queued: list[list[uuid.UUID]] = []

    async def queue_refolds(projects: list[uuid.UUID]) -> None:
        queued.append(list(projects))

    async def run_with_engine(coro: Any, _name: str, *, one_shot: bool) -> None:
        await coro

    monkeypatch.setattr(rename_repair.DatabaseSettings, 'from_env', classmethod(lambda _: None))
    monkeypatch.setattr(
        rename_repair, 'owner_connection', lambda _s: contextlib.nullcontext(_Conn())
    )
    monkeypatch.setattr(rename_repair, 'queue_refolds', queue_refolds)
    monkeypatch.setattr(rename_repair, 'run_with_engine', run_with_engine)
    return queued


def test_a_repaired_project_is_queued_after_each_pass_and_then_no_more(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = _wire(monkeypatch)

    def run() -> None:
        rename_repair.repair_renamed_classes()
        assert store.mark is not None
        store.mark['refolds_queued'] = [str(P)]  # what queueing marks

    run()
    assert queued == [[P]]
    run()  # old workers may have run the first rebuild
    assert queued == [[P], [P]]
    run()
    assert queued == [[P], [P]]


def test_an_unfinished_pass_still_queues_the_projects_it_recorded(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = _wire(monkeypatch)
    times = iter([0.0, 0.0, 1e9])
    scan = rename_repair.scan
    monkeypatch.setattr(
        rename_repair, 'scan', lambda conn: scan(conn, batch=1, clock=lambda: next(times))
    )
    rename_repair.repair_renamed_classes()
    assert queued == [[P]]


def test_an_error_never_leaves_the_step(store: _Store, monkeypatch: pytest.MonkeyPatch) -> None:
    queued = _wire(monkeypatch)

    def refused(*_args: Any) -> list:
        raise RuntimeError('statement refused')

    monkeypatch.setattr(rename_repair.repo, 'claim_pairs', refused)
    rename_repair.repair_renamed_classes()
    assert queued == []
    assert store.mark is None


@pytest.mark.asyncio
async def test_a_busy_or_failing_project_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[uuid.UUID] = []
    busy, broken, fine = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    async def queue(project: uuid.UUID) -> None:
        seen.append(project)
        if project == busy:
            raise rename_repair.RequestRejectedError(409, {'error': 'job_busy'})
        if project == broken:
            raise RuntimeError('no row could be written')

    monkeypatch.setattr(rename_repair, '_queue_refold', queue)
    await rename_repair.queue_refolds([busy, broken, fine])
    assert seen == [busy, broken, fine]

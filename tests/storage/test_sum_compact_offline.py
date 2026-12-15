"""The compactor's statements and the job loop, read without a database (15b sections 6.5 and 6.6)."""

from __future__ import annotations

import asyncio
import contextlib
import re
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.db.repos import sum_compact as repo
from src.domain import tallies
from src.services.periodic import sum_compact as service
from tests._fake_args import fake_as, fake_job_context


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')


def test_one_statement_moves_a_batch_by_delete_returning_into_every_base_table() -> None:
    sql = repo.compact_sql()
    assert 'DELETE FROM sum_deltas d USING batch b' in sql
    assert 'RETURNING d.*' in sql
    assert 'FOR UPDATE SKIP LOCKED' in sql  # a second compactor takes another batch
    assert (
        'ORDER BY kind, delta_id LIMIT :batch' in sql
    )  # the oldest deltas first, by the primary key
    assert 'OFFSET' not in sql
    for table in (
        'sum_items', 'sum_review', 'sum_region', 'sum_box', 'sum_photos', 'photo_counts',
        'sum_cluster', 'sum_cluster_class', 'sum_cluster_review', 'sum_cluster_dup', 'sum_timeline',
    ):  # fmt: skip
        assert f'INSERT INTO {table} AS s' in sql
    assert sql.count('ON CONFLICT') == 11
    assert 'SELECT (SELECT count(*) FROM moved) AS n_moved' in sql


def test_each_upsert_conflicts_on_its_primary_key_and_orders_its_rows_by_the_group_keys() -> None:
    sql = repo.compact_sql()
    assert (
        'ON CONFLICT (project_id, source, class_id, class_source, label_source, class_validated, excluded, holdout)'
        in sql
    )
    assert 'ON CONFLICT (photo_key) DO UPDATE' in sql  # no project_id in its key (round 3 item 1)
    upserts = re.split(r'\bk\d+ AS \(', sql)[1:]
    assert len(upserts) == 11
    assert 'ON CONFLICT (partition_id, cluster_uid, detector_class_name) DO UPDATE' in sql
    for chunk in upserts:
        assert 'ORDER BY' in chunk  # one lock order for two compactors


def test_a_delta_for_an_erased_photo_is_not_applied_to_a_row_that_cannot_exist() -> None:
    sql = repo.compact_sql()
    assert 'm.photo_key IN (SELECT photo_key FROM live)' in sql


def test_the_photos_of_the_count_deltas_are_key_share_locked_in_key_order_before_the_insert() -> (
    None
):
    """A plain ``EXISTS`` reads a snapshot: an erasure that commits after it makes the foreign key
    check of the insert fail. ``FOR KEY SHARE`` (PostgreSQL 18, SELECT locking clause) waits for
    that erasure and skips the row it deleted, so the insert only sees photos that cannot go."""
    sql = repo.compact_sql()
    live = re.search(r'live AS MATERIALIZED \((.*?)\),\s*k6 AS', sql, re.DOTALL)
    assert live, 'the locked photo set is a materialized CTE read by the photo_counts upsert'
    body = ' '.join(live.group(1).split())
    assert 'FROM photos' in body
    assert 'SELECT photo_key FROM moved WHERE kind = 6' in body
    assert body.endswith('ORDER BY photo_key FOR KEY SHARE OF photos')
    assert 'EXISTS (SELECT 1 FROM photos' not in sql


def test_every_kind_has_one_spec_with_its_view_and_a_truth_query() -> None:
    assert [s.kind for s in repo.SPECS] == list(tallies.KINDS)
    for spec in repo.SPECS:
        assert spec.view == f'{spec.table}_now'
        assert ':p' in spec.truth


def test_the_rebuild_inserts_the_difference_between_the_truth_and_the_view() -> None:
    for spec in repo.SPECS:
        sql = repo.rebuild_sql(spec)
        assert sql.startswith('INSERT INTO sum_deltas')
        assert f'FROM {spec.view} WHERE project_id = :p' in sql
        assert 'sum(t0) - sum(r0) AS d0' in sql
        assert re.search(r'WHERE d0 <> 0', sql)


def test_the_photo_counts_rebuild_corrects_the_four_measures_in_m() -> None:
    sql = repo.rebuild_sql(next(s for s in repo.SPECS if s.kind == tallies.KIND_PHOTO_COUNTS))
    assert 'ARRAY[k.d1, k.d2, k.d3, k.d4]' in sql
    assert 'INSERT INTO sum_deltas (project_id, kind, photo_key, n, m)' in sql


def test_the_review_truth_counts_only_the_tallied_tabs() -> None:
    truth = repo.SPECS[1].truth
    for tab in ('to_label', 'check_machine', 'audit'):
        assert f"SELECT '{tab}' AS tab" in truth
    assert "'uncertainty'" not in truth
    assert "'all'" not in truth


def test_a_rebuild_of_an_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError, match='no summary of kind'):
        asyncio.run(
            repo.rebuild_tallies(
                fake_as(async_sessionmaker[AsyncSession], object()), PROJECT, kinds=[42]
            )
        )


class RecordingSession:
    """Stands in for an AsyncSession: records the order of what the rebuild does to it."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.open = False

    def in_transaction(self) -> bool:
        return self.open

    async def connection(self, *, execution_options: dict[str, str]) -> None:
        self.open = True
        self.events.append(f'connection:{execution_options["isolation_level"]}')

    async def execute(self, statement: Any, _params: Any = None) -> Any:
        tag = re.search(r'SELECT :p, (\d+)', str(statement))
        assert tag is not None
        self.events.append('execute:' + tag.group(1))
        return SimpleNamespace(rowcount=0)

    async def commit(self) -> None:
        self.events.append('commit')
        self.open = False

    async def rollback(self) -> None:
        self.events.append('rollback')
        self.open = False


def test_every_kind_of_one_rebuild_is_read_in_one_repeatable_read_transaction() -> None:
    events: list[str] = []
    opened: list[int] = []

    @contextlib.asynccontextmanager
    async def factory() -> Any:
        opened.append(1)
        yield RecordingSession(events)

    result = asyncio.run(
        repo.rebuild_tallies(fake_as(async_sessionmaker[AsyncSession], factory), PROJECT)
    )
    assert len(opened) == 1  # one session, so one connection and one snapshot
    kinds = [spec.kind for spec in repo.SPECS]
    assert events == ['connection:REPEATABLE READ', *(f'execute:{k}' for k in kinds), 'commit']
    assert sorted(result) == kinds


# --- the job loop ----------------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Ctx:
    project_id: uuid.UUID | None = PROJECT

    def __init__(self, cancel_after: int | None = None) -> None:
        self.sessions = 0
        self.cancel_after = cancel_after
        self.progress_calls: list[int] = []

    def cancelled(self) -> bool:
        return self.cancel_after is not None and self.sessions >= self.cancel_after

    @contextlib.asynccontextmanager
    async def session(self) -> Any:
        self.sessions += 1
        yield object()

    async def progress(self, done: int, *_a: Any, **_k: Any) -> None:
        self.progress_calls.append(done)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(service, 'time', SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(service, 'asyncio', SimpleNamespace(sleep=clock.sleep))
    return clock


def scripted(monkeypatch: pytest.MonkeyPatch, answers: list[int | Exception]) -> list[int]:
    seen: list[int] = []

    async def compact_batch(_s: Any, project: uuid.UUID, *, batch: int = 0) -> int:
        assert project == PROJECT
        seen.append(len(seen))
        answer = answers.pop(0) if answers else 0
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(service.repo, 'compact_batch', compact_batch)
    return seen


def test_the_job_exits_when_a_pass_finds_no_deltas_for_the_idle_time(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    scripted(monkeypatch, [40, 25])
    result = asyncio.run(service.run(fake_job_context(Ctx())))
    assert result == {'moved': 65, 'batches': 2}
    quiet = clock.now - 2 * service.PASS_PAUSE_S  # the two busy passes each paused once
    assert service.IDLE_EXIT_S <= quiet < service.IDLE_EXIT_S + 2 * service.PASS_PAUSE_S


def test_a_full_batch_is_followed_at_once_by_the_next_with_no_pause(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    scripted(monkeypatch, [repo.BATCH, repo.BATCH, 3])
    asyncio.run(service.run(fake_job_context(Ctx())))
    # the two full batches did not sleep; the 3-row batch slept once, then each idle pass
    assert len(clock.sleeps) == 1 + round(service.IDLE_EXIT_S / service.PASS_PAUSE_S)


def test_a_busy_project_stops_the_job_before_the_soft_limit(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    scripted(monkeypatch, [1] * 100_000)
    asyncio.run(service.run(fake_job_context(Ctx())))
    assert service.MAX_RUN_S <= clock.now < service.MAX_RUN_S + 1
    from src.config.job_kinds import KINDS

    assert KINDS['sum_compact'].soft_limit_s > service.MAX_RUN_S


def test_a_cancelled_job_stops_at_the_next_boundary(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    seen = scripted(monkeypatch, [1] * 50)
    asyncio.run(service.run(fake_job_context(Ctx(cancel_after=3))))
    assert len(seen) == 3


def test_a_deadlock_between_two_compactors_is_retried_whole(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    deadlock = DBAPIError('stmt', {}, fake_as(BaseException, SimpleNamespace(sqlstate='40P01')))
    seen = scripted(monkeypatch, [deadlock, 7])
    result = asyncio.run(service.run(fake_job_context(Ctx())))
    assert result['moved'] == 7
    assert len(seen) >= 2


def test_another_error_is_not_swallowed(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    other = DBAPIError('stmt', {}, fake_as(BaseException, SimpleNamespace(sqlstate='23505')))
    scripted(monkeypatch, [other])
    with pytest.raises(DBAPIError):
        asyncio.run(service.run(fake_job_context(Ctx())))


def test_the_job_needs_a_project(clock: Clock) -> None:
    ctx = Ctx()
    ctx.project_id = None
    with pytest.raises(ValueError, match='one project'):
        asyncio.run(service.run(fake_job_context(ctx)))


def test_the_timeline_is_kind_11_with_its_own_table_and_view() -> None:
    spec = next(s for s in repo.SPECS if s.kind == tallies.KIND_TIMELINE)
    assert tallies.KIND_TIMELINE == 11
    assert (spec.table, spec.view) == ('sum_timeline', 'sum_timeline_now')
    assert spec.conflict == ('project_id', 'bucket', 'vis')
    assert 'k11 AS (' in repo.compact_sql()
    assert 'INSERT INTO sum_timeline AS s (project_id, bucket, vis, n)' in repo.compact_sql()


def test_the_timeline_truth_reads_photo_state_through_the_shared_bucket_and_visibility_rules() -> (
    None
):
    from src.domain.library_visibility import VISIBILITY_SQL

    spec = next(s for s in repo.SPECS if s.kind == tallies.KIND_TIMELINE)
    assert 'FROM photo_state WHERE project_id = :p' in spec.truth
    assert tallies.BUCKET_SQL in spec.truth
    assert VISIBILITY_SQL in spec.truth
    sql = repo.rebuild_sql(spec)
    assert sql.startswith('INSERT INTO sum_deltas (project_id, kind, bucket, vis, n)')


def test_the_drift_check_recounts_the_timeline_with_the_other_kinds() -> None:
    import inspect

    default = inspect.signature(repo.rebuild_tallies).parameters['kinds'].default
    assert tallies.KIND_TIMELINE in default

"""Schedule, tick and retention of the library backup (chapter 11, lane L-SC): the slots of a target's time zone,
the order the tick starts the run, its check and its prune, and what a paused queue does.

The database reads are replaced by plain rows and the tick's start function is recorded, so no test here needs a
database and none carries the ``db`` marker (a marker on these hid them from the default selection). The retention
bar against a database (the points kept equal the policy's, the index equals the repository) is
``tests/db/test_backup_retention_db.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients import restic
from src.core import metrics
from src.services.backup import retention, schedule, state
from src.services.periodic import backup as tick_mod


UTC = dt.UTC
TARGET_ID = uuid.UUID('11111111-1111-4111-8111-111111111111')


def target(**over: Any) -> Any:
    base: dict[str, Any] = {
        'target_key': 1,
        'target_id': TARGET_ID,
        'name': 'local',
        'enabled': True,
        'time_zone': 'UTC',
        'schedule_hour': 3,
        'every_hours': 24,
        'verify_every_days': 7,
        'keep_daily': 14,
        'keep_weekly': 8,
        'keep_monthly': 12,
    }
    return SimpleNamespace(**{**base, **over})


def run(started: dt.datetime, *, minutes: int = 40, verified: dt.datetime | None = None) -> Any:
    return SimpleNamespace(
        run_id=uuid.uuid4(),
        started_at=started,
        finished_at=started + dt.timedelta(minutes=minutes),
        verified_at=verified,
    )


def at(day: int, hour: int, minute: int = 0, month: int = 12) -> dt.datetime:
    return dt.datetime(2026, month, day, hour, minute, tzinfo=UTC)


def facts(**over: Any) -> schedule.Facts:
    return schedule.Facts(
        last_success=over.get('success', {}),
        last_verified=over.get('verified', {}),
        pending_verify=over.get('pending', {}),
        last_prune=over.get('prune', {}),
    )


# --- slots ----------------------------------------------------------------------------------------------


def test_a_target_is_not_due_before_its_hour_and_is_due_from_it() -> None:
    last = run(at(1, 3, 5))
    assert schedule.due_slot(target(), last, at(2, 2, 59)) is None
    assert schedule.due_slot(target(), last, at(2, 3, 0)) is not None


def test_a_nightly_backup_does_not_drift_by_the_time_the_run_took() -> None:
    last = run(at(1, 3, 40), minutes=50)  # started late, finished 04:30
    assert schedule.due_slot(target(), last, at(2, 3, 0)) is not None


def test_a_target_that_never_ran_is_due_at_once() -> None:
    assert schedule.due_slot(target(), None, at(1, 14)) is not None


def test_a_disabled_target_is_never_due() -> None:
    assert schedule.due_slot(target(enabled=False), None, at(1, 14)) is None


def test_every_forty_eight_hours_skips_the_next_night() -> None:
    last = run(at(1, 3, 5))
    t = target(every_hours=48)
    assert schedule.due_slot(t, last, at(2, 4)) is None
    assert schedule.due_slot(t, last, at(3, 3, 1)) is not None


def test_a_six_hour_period_gives_four_slots_a_day() -> None:
    t = target(every_hours=6)
    slots = {schedule.hour_index(at(2, h), t) // t.every_hours for h in range(24)}
    assert len(slots) == 5  # the 00:00-02:59 hours still belong to the day before's last slot


def test_the_hour_is_the_hour_of_the_targets_zone() -> None:
    t = target(time_zone='Australia/Sydney', schedule_hour=3)  # UTC+11 in December
    last = run(at(1, 16, 5))  # 03:05 on 2 December in Sydney
    assert schedule.due_slot(t, last, at(2, 15, 59)) is None  # 02:59 on the 3rd
    assert schedule.due_slot(t, last, at(2, 16, 0)) is not None  # 03:00 on the 3rd


def test_the_hour_a_clock_goes_forward_still_starts_one_slot_a_day() -> None:
    t = target(time_zone='Europe/Berlin', schedule_hour=2)
    saturday = run(dt.datetime(2026, 3, 28, 1, 5, tzinfo=UTC))  # 02:05 CET
    # 29 March 2026: 02:00 does not exist; 03:00 CEST = 01:00 UTC
    assert schedule.due_slot(t, saturday, dt.datetime(2026, 3, 29, 0, 59, tzinfo=UTC)) is None
    assert schedule.due_slot(t, saturday, dt.datetime(2026, 3, 29, 1, 0, tzinfo=UTC)) is not None


def test_the_hour_a_clock_goes_back_does_not_start_a_second_run() -> None:
    t = target(time_zone='Europe/Berlin', schedule_hour=2)
    # 25 October 2026: 02:00-02:59 happens twice; the first one started the run at 00:05 UTC
    first = run(dt.datetime(2026, 10, 25, 0, 5, tzinfo=UTC))
    assert schedule.due_slot(t, first, dt.datetime(2026, 10, 25, 1, 10, tzinfo=UTC)) is None
    assert schedule.due_slot(t, first, dt.datetime(2026, 10, 26, 1, 0, tzinfo=UTC)) is not None


def test_next_due_is_the_next_slots_start_and_never_in_the_past() -> None:
    last = run(at(1, 3, 5))
    assert schedule.next_due_at(target(), last, last, at(1, 9)) == at(2, 3)
    assert schedule.next_due_at(target(), last, last, at(5, 9)) == at(5, 9)
    assert schedule.next_due_at(target(), None, None, at(5, 9)) == at(5, 9)
    assert schedule.next_due_at(target(enabled=False), last, last, at(1, 9)) is None


@pytest.mark.parametrize(
    ('every_hours', 'attempted_at', 'now', 'expected'),
    [
        (24, at(2, 3, 5), at(2, 9), at(3, 3)),
        (48, at(3, 3, 5), at(3, 9), at(4, 3)),
        (6, at(1, 9, 5), at(1, 10), at(1, 15)),
    ],
)
def test_next_due_after_a_failed_run_is_the_next_slot(
    every_hours: int, attempted_at: dt.datetime, now: dt.datetime, expected: dt.datetime
) -> None:
    t = target(every_hours=every_hours)
    last = run(at(1, 3, 5))
    assert schedule.next_due_at(t, last, run(attempted_at), now) == expected


def test_next_due_of_a_first_backup_that_failed_is_the_next_slot() -> None:
    assert schedule.next_due_at(target(), None, run(at(1, 3, 5)), at(1, 9)) == at(2, 3)


def test_next_due_is_now_in_a_new_slot_that_was_not_tried_yet() -> None:
    last = run(at(1, 3, 5))
    assert schedule.next_due_at(target(), last, run(at(2, 3, 5)), at(3, 3, 1)) == at(3, 3, 1)


# --- the order of the starts ---------------------------------------------------------------------------


def test_a_due_backup_starts_with_its_slot_key_and_the_target_id() -> None:
    starts = schedule.plan_starts([target()], facts(), at(1, 14))
    assert [s.kind for s in starts] == ['backup_run']
    assert starts[0].params == {'target_id': str(TARGET_ID)}
    assert starts[0].key.startswith('backup_run:local:')


def test_the_same_slot_gives_the_same_key_on_every_tick() -> None:
    a = schedule.plan_starts([target()], facts(), at(1, 14, 0))
    b = schedule.plan_starts([target()], facts(), at(1, 14, 10))
    assert a[0].key == b[0].key


def _run_key_at(every_hours: int, last: Any, now: dt.datetime) -> str:
    starts = schedule.plan_starts(
        [target(every_hours=every_hours)], facts(success={1: last}, prune={1: last}), now
    )
    (key,) = [s.key for s in starts if s.kind == 'backup_run']
    return key


@pytest.mark.parametrize(
    ('every_hours', 'failed_at', 'next_slot_at'),
    [(24, at(2, 3, 0), at(3, 3, 0)), (48, at(3, 3, 0), at(4, 3, 0)), (6, at(1, 9), at(1, 15))],
)
def test_a_failed_run_does_not_stop_the_schedule(
    every_hours: int, failed_at: dt.datetime, next_slot_at: dt.datetime
) -> None:
    """A used key answers the old job, also a failed one, so an overdue target needs a new key each slot."""
    last = run(at(1, 3, 5))
    failed = _run_key_at(every_hours, last, failed_at)
    assert _run_key_at(every_hours, last, failed_at + dt.timedelta(minutes=10)) == failed
    assert _run_key_at(every_hours, last, next_slot_at) != failed


def test_a_first_backup_that_failed_is_tried_again_the_next_day_of_a_long_period() -> None:
    t = target(every_hours=48)
    slots = [schedule.due_slot(t, None, at(day, 4)) for day in (1, 2, 3)]
    assert len(set(slots)) == 3


def test_follow_ups_come_before_the_next_backup_in_the_order_check_then_prune() -> None:
    done = run(at(1, 3, 5), verified=at(1, 4))
    pending = run(at(1, 3, 5))
    starts = schedule.plan_starts(
        [target()],
        facts(success={1: done}, pending={1: pending}),
        at(2, 3, 30),
    )
    assert [s.kind for s in starts] == ['backup_verify', 'backup_prune', 'backup_run']
    assert starts[0].params['run_id'] == str(pending.run_id)
    assert str(done.run_id) in starts[1].key


def test_a_check_that_could_not_run_is_started_again_the_next_day() -> None:
    """Such a check writes nothing on the backup, which stays pending: its key must not stay the same."""
    pending = run(at(1, 3, 5))

    def key(now: dt.datetime) -> str:
        starts = schedule.plan_starts([target()], facts(pending={1: pending}), now)
        (found,) = [s.key for s in starts if s.kind == 'backup_verify']
        return found

    assert key(at(1, 5)) == key(at(1, 23, 50))
    assert key(at(1, 5)) != key(at(2, 0, 10))


def test_a_prune_that_failed_is_started_again_the_next_day() -> None:
    done = run(at(1, 3, 5), verified=at(1, 4))

    def key(now: dt.datetime) -> str:
        starts = schedule.plan_starts([target()], facts(success={1: done}, verified={1: done}), now)
        (found,) = [s.key for s in starts if s.kind == 'backup_prune']
        return found

    assert key(at(1, 5)) == key(at(1, 23, 50))
    assert key(at(1, 5)) != key(at(2, 0, 10))


def test_no_prune_when_the_last_prune_is_newer_than_the_last_backup() -> None:
    done = run(at(1, 3, 5), verified=at(1, 4))
    pruned = run(at(1, 4, 30))
    starts = schedule.plan_starts(
        [target()], facts(success={1: done}, verified={1: done}, prune={1: pruned}), at(1, 6)
    )
    assert starts == []


def test_the_restore_check_is_started_when_the_last_one_is_older_than_its_period() -> None:
    done = run(at(7, 3, 5), verified=at(7, 3, 50))
    old = run(at(1, 3, 5), verified=at(1, 2))
    pruned = run(at(7, 4, 30))
    ok = facts(success={1: done}, verified={1: old}, prune={1: pruned})
    assert schedule.plan_starts([target()], ok, at(7, 5)) == []
    due = schedule.plan_starts([target()], ok, at(8, 2, 30))
    assert [s.kind for s in due] == ['backup_verify']


def test_a_disabled_target_starts_nothing_not_even_its_follow_ups() -> None:
    done = run(at(1, 3, 5))
    assert (
        schedule.plan_starts(
            [target(enabled=False)], facts(success={1: done}, pending={1: done}), at(2, 4)
        )
        == []
    )


# --- the tick ------------------------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def _lock(_lock_class: int, _obj: int = 0) -> Any:
    yield True


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, dict[str, str] | None]]:
    seen: list[tuple[str, str, dict[str, str] | None]] = []

    async def start(
        project: Any, kind: str, key: str, *, params: dict[str, str] | None = None, **_: Any
    ) -> bool:
        assert project is None
        seen.append((kind, key, params))
        return True

    monkeypatch.setattr(tick_mod, 'start_job_or_busy', start)
    monkeypatch.setattr(tick_mod, 'tick_lock', _lock)
    return seen


def test_the_tick_starts_every_planned_job_deployment_wide(
    started: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = [
        schedule.Start('backup_verify', 'v', {'target_id': 'x'}),
        schedule.Start('backup_run', 'r', {'target_id': 'x'}),
    ]

    async def read_plan(_now: dt.datetime) -> list[schedule.Start]:
        return plan

    monkeypatch.setattr(tick_mod.schedule, 'read_plan', read_plan)
    report = asyncio.run(tick_mod.tick(at(1, 4)))
    assert [s[0] for s in started] == ['backup_verify', 'backup_run']
    assert report.started == 2


def test_a_busy_group_counts_nothing_started(monkeypatch: pytest.MonkeyPatch) -> None:
    async def busy(*_a: Any, **_k: Any) -> bool:
        return False

    async def read_plan(_now: dt.datetime) -> list[schedule.Start]:
        return [schedule.Start('backup_run', 'r', {})]

    monkeypatch.setattr(tick_mod, 'start_job_or_busy', busy)
    monkeypatch.setattr(tick_mod, 'tick_lock', _lock)
    monkeypatch.setattr(tick_mod.schedule, 'read_plan', read_plan)
    assert asyncio.run(tick_mod.tick(at(1, 4))).started == 0


# --- retention: the prune job --------------------------------------------------------------------------


class FakeRepository:
    """The part of the restic client the prune calls; records the order of the calls. The repository it holds is
    empty (what goes from a full one is ``test_retention_runs.py``)."""

    def __init__(self, calls: list[str], *, fail: Exception | None = None) -> None:
        self.calls = calls
        self.fail = fail
        self.policy: Any = None

    def unlock(self, *, timeout_s: float) -> None:
        self.calls.append('unlock')

    def snapshots(self, *, timeout_s: float, tags: Any = ()) -> list[Any]:
        self.calls.append('snapshots')
        return []

    def forget(self, policy: Any, *, timeout_s: float) -> Any:
        self.calls.append('forget')
        if self.fail is not None:
            raise self.fail
        self.policy = policy
        return SimpleNamespace(removed=('a', 'b'), kept_count=14)

    def forget_snapshots(self, snapshots: Any, *, timeout_s: float) -> None:
        self.calls.append('forget_snapshots')

    def prune(self, *, timeout_s: float) -> None:
        self.calls.append('prune')
        assert timeout_s == retention.PRUNE_TIMEOUT_S


def _reconciler(calls: list[str]) -> Any:
    async def reconcile(_client: Any, target_key: int) -> Any:
        calls.append(f'reconcile:{target_key}')
        return SimpleNamespace(added=0, forgotten=2)

    return reconcile


def test_the_prune_applies_the_targets_policy_then_reconciles() -> None:
    calls: list[str] = []
    repo = FakeRepository(calls)
    result = asyncio.run(
        retention.prune(
            target(keep_daily=14, keep_weekly=8, keep_monthly=12),
            repo,
            reconcile=_reconciler(calls),
        )
    )
    assert calls == ['unlock', 'snapshots', 'forget', 'prune', 'reconcile:1']
    assert (repo.policy.keep_daily, repo.policy.keep_weekly, repo.policy.keep_monthly) == (
        14,
        8,
        12,
    )
    assert (result.removed, result.kept, result.forgotten_rows) == (2, 14, 2)


@pytest.mark.parametrize(
    ('error', 'code'),
    [
        (restic.RepositoryMissingError('gone', exit_code=10), 'target_missing'),
        (restic.WrongPasswordError('pw', exit_code=12), 'wrong_password'),
        (restic.RepositoryLockedError('locked', exit_code=11), 'repository_locked'),
        (restic.ResticFailedError('boom'), None),
    ],
)
def test_a_failed_forget_names_its_code_and_never_reconciles(
    error: Exception, code: str | None
) -> None:
    calls: list[str] = []
    with pytest.raises(retention.PruneFailedError) as caught:
        asyncio.run(
            retention.prune(
                target(), FakeRepository(calls, fail=error), reconcile=_reconciler(calls)
            )
        )
    assert caught.value.code == code
    assert calls == ['unlock', 'snapshots', 'forget']


def test_the_prune_job_is_a_registered_kind_of_the_backup_group() -> None:
    from src.config.job_kinds import KINDS

    kind = KINDS['backup_prune']
    assert (kind.queue, kind.exclusive_group, kind.project_scope) == (
        'backup',
        'backup',
        'deployment',
    )
    assert kind.soft_limit_s > retention.PRUNE_TIMEOUT_S


# --- the state of a target -----------------------------------------------------------------------------

NOW = at(10, 12)


def state_row(**over: Any) -> Any:
    return target(**{'enabled': True, 'every_hours': 24, 'verify_every_days': 7, **over})


def finished(started: dt.datetime, *, verified: dt.datetime | None = None, **over: Any) -> Any:
    base = run(started, verified=verified)
    base.__dict__.update({'status': 'succeeded', 'error_code': None, **over})
    return base


def state_of(row: Any, **facts: Any) -> str:
    return state.target_state(row, state.TargetFacts(**facts), NOW)


def test_a_fresh_checked_backup_is_ok() -> None:
    good = finished(at(10, 3), verified=at(9, 12))
    assert state_of(state_row(), last_run=good, last_success=good, last_verified=good) == 'ok'


def test_no_restore_point_for_twice_the_period_is_overdue() -> None:
    old = finished(at(8, 3), verified=at(8, 4))
    assert state_of(state_row(), last_run=old, last_success=old, last_verified=old) == 'overdue'
    near = finished(at(8, 13), verified=at(9, 4))
    assert state_of(state_row(), last_run=near, last_success=near, last_verified=near) == 'ok'


def test_a_refusal_or_failure_beats_overdue() -> None:
    old = finished(at(1, 3), verified=at(1, 4))
    failed = finished(at(10, 3), status='failed', error_code='target_missing')
    assert state_of(state_row(), last_run=failed, last_success=old) == 'target_missing'
    other = finished(at(10, 3), status='failed', error_code='dump_failed')
    assert state_of(state_row(), last_run=other, last_success=old) == 'failing'


def test_no_verified_run_for_twice_the_check_period_is_not_verified() -> None:
    good = finished(at(10, 3))
    assert state_of(state_row(), last_run=good, last_success=good) == 'not_verified'
    stale = finished(at(10, 3), verified=NOW - dt.timedelta(days=15))
    assert (
        state_of(state_row(), last_run=good, last_success=good, last_verified=stale)
        == 'not_verified'
    )
    inside = finished(at(10, 3), verified=at(10, 12) - dt.timedelta(days=13))
    assert state_of(state_row(), last_run=good, last_success=good, last_verified=inside) == 'ok'


def test_overdue_comes_before_not_verified() -> None:
    old = finished(at(1, 3))
    assert state_of(state_row(), last_run=old, last_success=old) == 'overdue'


def test_a_disabled_target_is_never_overdue_or_unverified() -> None:
    old = finished(at(1, 3))
    row = state_row(enabled=False)
    assert state_of(row, last_run=old, last_success=old) == 'ok'


def test_a_target_that_never_ran_says_so() -> None:
    assert state_of(state_row()) == 'never_run'


def test_the_gauge_carries_the_newest_restore_points_finish_time() -> None:
    good = finished(at(10, 3))
    schedule.publish_last_success([target()], {1: good})
    assert (
        metrics.BACKUP_LAST_SUCCESS.labels(target='local')._value.get()
        == good.finished_at.timestamp()
    )

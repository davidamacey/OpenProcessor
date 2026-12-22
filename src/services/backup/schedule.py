"""When a backup target is due, and which job the beat tick starts for it next (chapter 11, lane L-SC).

A target's schedule is a period of ``every_hours`` wall-clock hours in its own time zone whose first hour is
``schedule_hour``: slot ``n`` starts at local hour ``schedule_hour + n * every_hours`` counted from a fixed day
(Python ``zoneinfo``: https://docs.python.org/3/library/zoneinfo.html; the wall clock moves with the zone's
rules, a repeated or skipped hour never starts a slot twice or loses one). A target is due when its newest
restore point started in an earlier slot than now; while it stays due, each new slot (each day for periods over a
day) is a new key, so a failed run is tried again. Counting slots, and not "the newest success is older than
``every_hours``", keeps a nightly backup at its hour: a run that takes 40 minutes would otherwise push the next
start 40 minutes later every night.

The tick (``services/periodic/backup.py``) starts, per enabled target and in this order: the check of a backup
nobody checked, the periodic restore check, the prune of a backup that is not yet thinned, and a due backup. A
follow-up is started by the tick, never by the job before it: a job that starts another kind of its own
exclusive group gets ``job_busy`` (``src/services/jobs/service.py``). Each key carries the slot, or the run id and the day (so a failed follow-up is started again), so
a tick delivered twice starts one job.

Everything here but :func:`read_plan` is pure: no database, no clock (``now`` is an argument).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.core.metrics import BACKUP_LAST_SUCCESS
from src.db.repos import backup_runs as runs_repo, backup_targets as targets_repo, queue_controls
from src.db.session import async_session_factory, deployment_tx
from src.domain.backup_policy import restore_check_is_due
from src.domain.library_day import zone


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow

QUEUE: Final = 'backup'
KIND_RUN: Final = 'backup_run'
KIND_VERIFY: Final = 'backup_verify'
KIND_PRUNE: Final = 'backup_prune'
_REASON = 'backup schedule: the beat tick reads every target and what it did'
HOURS_PER_DAY: Final = 24


@dataclass(frozen=True)
class Start:
    """One job the tick starts: its kind, its idempotency key and its parameters."""

    kind: str
    key: str
    params: dict[str, str]


@dataclass(frozen=True)
class Facts:
    """What every target did, one mapping per statement, by ``target_key``."""

    last_success: Mapping[int, RunRow]
    last_verified: Mapping[int, RunRow]
    pending_verify: Mapping[int, RunRow]
    last_prune: Mapping[int, RunRow]


def hour_index(moment: dt.datetime, target: TargetRow) -> int:
    """Wall-clock hours of the target's zone since a fixed day, counted from ``schedule_hour``: a multiple of 24
    is the start of a local day's schedule hour."""
    local = moment.astimezone(zone(target.time_zone))
    return local.date().toordinal() * HOURS_PER_DAY + local.hour - target.schedule_hour


def index_start(index: int, target: TargetRow) -> dt.datetime:
    """The instant (UTC) of an hour index; an hour the zone skips starts at the instant after the gap."""
    days, hour = divmod(index + target.schedule_hour, HOURS_PER_DAY)
    local = dt.datetime.combine(
        dt.date.fromordinal(days), dt.time(hour), tzinfo=zone(target.time_zone)
    )
    return local.astimezone(dt.UTC)


def _next_index(target: TargetRow, last_success: RunRow) -> int:
    """The hour index at which the target is next due after ``last_success``.

    Up to a day the period is a slot of the fixed grid (``schedule_hour`` plus whole periods), so a nightly
    backup stays at its hour however long it ran. Longer periods count from the schedule hour of the day of
    the newest restore point, so every second night is every second night whichever day the first ran.
    """
    last = hour_index(last_success.started_at, target)
    if target.every_hours <= HOURS_PER_DAY:
        return (last // target.every_hours + 1) * target.every_hours
    return last // HOURS_PER_DAY * HOURS_PER_DAY + target.every_hours


def due_slot(target: TargetRow, last_success: RunRow | None, now: dt.datetime) -> int | None:
    """The hour index of the slot that starts a backup now (the idempotency key's slot), else ``None``.

    The slot is the one ``now`` is in (the period, or the day for a longer period), not the first one missed:
    a key answers its old job for as long as that row is kept, also a failed one.
    """
    if not target.enabled:
        return None
    here = hour_index(now, target)
    if last_success is not None and here < _next_index(target, last_success):
        return None
    step = min(target.every_hours, HOURS_PER_DAY)
    return here // step * step


def next_due_at(
    target: TargetRow, last_success: RunRow | None, last_run: RunRow | None, now: dt.datetime
) -> dt.datetime | None:
    """When the next scheduled backup starts: never in the past (a target that is due now is due now);
    ``None`` for a disabled target. A target whose slot already has a run (``last_run``, a failed one) is tried
    again when the next slot starts."""
    if not target.enabled:
        return None
    slot = due_slot(target, last_success, now)
    if slot is None and last_success is not None:
        return max(index_start(_next_index(target, last_success), target), now)
    if slot is None or last_run is None or hour_index(last_run.started_at, target) < slot:
        return now
    return max(index_start(slot + min(target.every_hours, HOURS_PER_DAY), target), now)


def _run_key(target: TargetRow, slot: int) -> str:
    return f'{KIND_RUN}:{target.name}:{slot}'


def _verify_key(target: TargetRow, run: RunRow, now: dt.datetime) -> str:
    """One check of a run a day: a check that could not run is started again."""
    return f'{KIND_VERIFY}:{target.name}:{run.run_id}:{now.date().isoformat()}'


def plan_starts(targets: list[TargetRow], facts: Facts, now: dt.datetime) -> list[Start]:
    """The jobs to start now, follow-ups of every target first, then the backups that are due.

    Every job of the backup group excludes the others, so the tick starts them all and the first one wins:
    the others get ``job_busy`` and come again at the next tick.
    """
    follow_ups: list[Start] = []
    runs: list[Start] = []
    for target in targets:
        if not target.enabled:
            continue
        key = target.target_key
        wire = {'target_id': str(target.target_id)}
        pending = facts.pending_verify.get(key)
        success = facts.last_success.get(key)
        if pending is not None:
            follow_ups.append(
                Start(
                    KIND_VERIFY,
                    _verify_key(target, pending, now),
                    {**wire, 'run_id': str(pending.run_id)},
                )
            )
        elif success is not None and restore_check_is_due(
            target.verify_every_days, _verified_at(facts.last_verified.get(key)), now
        ):
            follow_ups.append(
                Start(
                    KIND_VERIFY,
                    _verify_key(target, success, now),
                    {**wire, 'run_id': str(success.run_id)},
                )
            )
        prune = facts.last_prune.get(key)
        if (
            success is not None
            and success.finished_at is not None
            and (prune is None or success.finished_at > prune.started_at)
        ):
            follow_ups.append(
                Start(
                    KIND_PRUNE,
                    f'{KIND_PRUNE}:{target.name}:{success.run_id}:{now.date().isoformat()}',
                    wire,
                )
            )
        slot = due_slot(target, success, now)
        if slot is not None:
            runs.append(Start(KIND_RUN, _run_key(target, slot), wire))
    return follow_ups + runs


def _verified_at(verified: RunRow | None) -> dt.datetime | None:
    return None if verified is None else verified.verified_at


def publish_last_success(targets: list[TargetRow], last_success: Mapping[int, RunRow]) -> None:
    """Set ``op_backup_last_success_timestamp`` of every target that has a restore point."""
    for target in targets:
        success = last_success.get(target.target_key)
        if success is not None and success.finished_at is not None:
            BACKUP_LAST_SUCCESS.labels(target=target.name).set(success.finished_at.timestamp())


async def read_plan(now: dt.datetime) -> list[Start]:
    """The jobs the tick starts at ``now``; none while the ``backup`` queue is paused (the target becomes
    ``overdue`` in time, as the person asked). The gauge is set either way."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        targets = await targets_repo.list_all(session)
        facts = Facts(
            last_success=await runs_repo.last_successes(session),
            last_verified=await runs_repo.last_verified(session),
            pending_verify=await runs_repo.pending_verifies(session),
            last_prune=await runs_repo.last_prunes(session),
        )
        paused = await session.run_sync(queue_controls.is_paused, QUEUE)
    publish_last_success(targets, facts.last_success)
    return [] if paused else plan_starts(targets, facts, now)

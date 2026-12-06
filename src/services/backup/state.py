"""The state of a backup target, computed when it is served (chapter 11, lane L-SC).

One of ``ok``, ``never_run``, ``overdue``, ``failing``, ``target_missing``, ``target_full``, ``wrong_password``,
``not_verified``. A refusal that stopped the newest run names itself; any other failed run is ``failing``. For a
target whose newest run did not fail, ``overdue`` means no restore point for twice ``every_hours`` (the beat tick
should have made one: the queue is paused, the worker is down, or runs are skipped) and ``not_verified`` means no
verified run for twice ``verify_every_days``. A disabled target is never overdue or unverified: the person
turned it off. The frontend only shows the state, its tone and its sentence.

Pure: no database, no clock (``now`` is an argument).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast


if TYPE_CHECKING:
    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow
    from src.schemas.curation.backup import BackupTargetState

REFUSALS = ('target_missing', 'target_full', 'wrong_password')
"""The error codes that are a target's state of their own (the three the person fixes outside the page)."""
LATE_FACTOR = 2


@dataclass(frozen=True)
class TargetFacts:
    """What a target did lately: its newest backup run, newest restore point, the run whose restore test passed
    most recently (``last_verified``, by the test's time) and the newest-made backup that passed one (``last_good``)."""

    last_run: RunRow | None = None
    last_success: RunRow | None = None
    last_verified: RunRow | None = None
    last_good: RunRow | None = None


def _of_newest_run(row: TargetRow, facts: TargetFacts) -> BackupTargetState | None:
    """The state the newest backup run settles, or ``None`` when it leaves the question to the clock."""
    last = facts.last_run
    if last is None:
        return 'never_run'
    if last.status == 'failed':
        return (
            cast('BackupTargetState', last.error_code) if last.error_code in REFUSALS else 'failing'
        )
    if last.status == 'running' and facts.last_success is None:
        return 'never_run'
    return 'ok' if not row.enabled else None


def _is_overdue(row: TargetRow, success: RunRow | None, now: dt.datetime) -> bool:
    if success is None:
        return False
    return now - (success.finished_at or success.started_at) > dt.timedelta(
        hours=LATE_FACTOR * row.every_hours
    )


def _is_unverified(row: TargetRow, verified: RunRow | None, now: dt.datetime) -> bool:
    if verified is None or verified.verified_at is None:
        return True
    return now - verified.verified_at > dt.timedelta(days=LATE_FACTOR * row.verify_every_days)


def target_state(row: TargetRow, facts: TargetFacts, now: dt.datetime) -> BackupTargetState:
    """The state of ``row`` at ``now``; a run still running leaves the state the last finished run gave."""
    settled = _of_newest_run(row, facts)
    if settled is not None:
        return settled
    if _is_overdue(row, facts.last_success, now):
        return 'overdue'
    return 'not_verified' if _is_unverified(row, facts.last_verified, now) else 'ok'

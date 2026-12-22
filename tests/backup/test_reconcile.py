"""The reconcile: which restore points the repository holds, from its snapshots.

Offline: snapshots are built by hand. The upsert, the forgotten marking and their plans are in
``tests/db/test_backup_reconcile_db.py`` and ``tests/db/test_backup_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid

import pytest

from src.clients.restic import ResticFailedError, Snapshot
from src.db.repos import backup_runs as runs_repo
from src.domain import backup_words as words
from src.services.backup import reconcile


T0 = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.UTC)
RUN_A = uuid.UUID('2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92')
RUN_B = uuid.UUID('7c1e5a40-92d3-4b6f-8a1c-5e0d2f9b3a64')


def _snap(sid: str, minutes: int, *tags: str, paths: tuple[str, ...] = ()) -> Snapshot:
    return Snapshot(
        id=sid * 8 if len(sid) == 1 else sid,
        time=T0 + dt.timedelta(minutes=minutes),
        tags=tags,
        paths=paths,
        hostname='openprocessor',
    )


def _run(run: uuid.UUID, db_at: int, last_files_at: int | None, *, first_files_at: int | None = 0):
    out = [_snap('d', db_at, 'op', f'run:{run}', 'db')]
    if first_files_at is not None:
        out.append(_snap('a', first_files_at, 'op', f'run:{run}', 'files'))
    if last_files_at is not None:
        manifest = ('/scratch/jobs/0b2c0000-0000-4000-8000-000000000000/manifest',)
        out.append(_snap('b', last_files_at, 'op', f'run:{run}', 'files', paths=manifest))
    return out


def test_a_run_with_a_dump_and_a_file_pass_after_it_is_a_point_with_both_ids() -> None:
    points, present = reconcile.points_of(_run(RUN_A, db_at=5, last_files_at=8))
    [point] = points
    assert point.run_id == RUN_A
    assert point.db_snapshot == 'd' * 8
    assert point.files_snapshots == ('a' * 8, 'b' * 8)
    assert point.started_at == T0
    assert point.finished_at == T0 + dt.timedelta(minutes=8)
    assert present == {'d' * 8}


def test_a_run_that_stopped_after_the_dump_has_no_file_pass_after_it_and_is_no_point() -> None:
    points, present = reconcile.points_of(_run(RUN_A, db_at=5, last_files_at=None))
    assert points == []
    assert present == {'d' * 8}  # its dump is in the repository all the same


def test_the_last_pass_is_known_by_its_manifest_folder_when_the_clock_stepped_back() -> None:
    [point] = reconcile.points_of(_run(RUN_A, db_at=5, last_files_at=-60))[0]
    assert point.files_snapshots == (
        'a' * 8,
        'b' * 8,
    )  # the last pass last, whatever the clock said


def test_a_run_whose_only_file_pass_holds_no_manifest_is_no_point() -> None:
    assert reconcile.points_of(_run(RUN_A, db_at=0, last_files_at=None, first_files_at=5))[0] == []


def test_a_source_folder_named_manifest_is_no_last_pass() -> None:
    """A first pass over a person's own folder of that name, and no last pass: the run stopped after its dump."""
    snapshots = _run(RUN_A, db_at=5, last_files_at=None)
    snapshots[1] = _snap('a', 8, 'op', f'run:{RUN_A}', 'files', paths=('/photos/manifest',))
    assert reconcile.points_of(snapshots)[0] == []


def test_a_run_without_a_dump_is_no_point() -> None:
    only_files = [_snap('a', 0, 'op', f'run:{RUN_A}', 'files')]
    assert reconcile.points_of(only_files) == ([], set())


def test_runs_are_told_apart_and_a_snapshot_with_no_run_tag_is_ignored() -> None:
    other = [_snap('x', 1, 'op', 'something-else'), _snap('y', 2, 'op', 'run:not-a-uuid', 'db')]
    snaps = [*_run(RUN_A, 5, 8), *_run(RUN_B, 15, 18, first_files_at=10), *other]
    points, present = reconcile.points_of(snaps)
    assert {p.run_id for p in points} == {RUN_A, RUN_B}
    assert len(present) == 1  # both dumps carry the same fake id here


def test_points_come_oldest_first_so_a_later_cursor_never_precedes_an_earlier_one() -> None:
    snaps = [*_run(RUN_B, 15, 18, first_files_at=10), *_run(RUN_A, 5, 8)]
    points, _ = reconcile.points_of(snaps)
    assert [p.run_id for p in points] == [RUN_A, RUN_B]


class _Client:
    def __init__(self, snaps: list[Snapshot] | Exception) -> None:
        self.snaps = snaps
        self.asked: list[tuple[float, tuple[str, ...]]] = []

    def snapshots(self, *, timeout_s: float, tags=()) -> list[Snapshot]:
        self.asked.append((timeout_s, tuple(tags)))
        if isinstance(self.snaps, Exception):
            raise self.snaps
        return self.snaps


def test_the_listing_asks_for_the_products_snapshots_only_with_a_timeout() -> None:
    client = _Client(_run(RUN_A, 5, 8))
    points, present = asyncio.run(reconcile.read_points(client))
    assert client.asked == [(reconcile.SNAPSHOTS_TIMEOUT_S, ('op',))]
    assert len(points) == 1
    assert present == {'d' * 8}


def test_a_listing_that_fails_is_an_error_never_an_empty_repository() -> None:
    client = _Client(ResticFailedError('repository gone', exit_code=1))
    with pytest.raises(ResticFailedError):
        asyncio.run(reconcile.read_points(client))


def test_this_module_starts_no_restic() -> None:
    from pathlib import Path

    text = Path(reconcile.__file__).read_text(encoding='utf-8')
    assert 'subprocess' not in text
    assert "'restic'" not in text


def test_a_run_adopted_from_a_stopped_worker_is_partial_and_says_its_files_were_not_checked() -> (
    None
):
    """Its worker never ran the unreadable-file check, so it is kept and restorable but not fully good."""
    assert (
        "status = 'partial', error_code = 'backup_interrupted'"
        in runs_repo.R4_ADOPT_POINTS_SQL.text
    )
    said = words.run_message('backup', 'partial', 'backup_interrupted')
    assert said == words.PARTIAL_UNCHECKED
    assert words.partial_message([], 'backup_interrupted') == words.PARTIAL_UNCHECKED
    assert words.run_message('backup', 'partial', None) == words.PARTIAL

"""The chapter 11 kit after the gate's seventh run: the account restore's own writes, the bucket object put back, a
walk slug that fits (lane EK11).

Every expected value is written out by hand. Nothing here needs docker.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scripts.bench.backup_eval_rows import rows_restore, snapshot
from tests.scripts._backup_eval_fakes import World


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _roundtrip(
    tmp_path: Path, tamper: Callable[[dict[str, Any]], None]
) -> dict[str, dict[str, Any]]:
    world = World()
    world.tamper = tamper
    verdicts = rows_restore.row_roundtrip(world.ctx(tmp_path, walk_cmd='walk.sh --go'))
    return {v['bar']: v for v in verdicts}


def test_the_account_restore_writes_are_no_count_difference(tmp_path: Path) -> None:
    got = _roundtrip(tmp_path, lambda lib: None)
    assert got['roundtrip_table_count_differences']['verdict'] == 'pass'
    assert got['roundtrip_account_restore_writes']['verdict'] == 'pass'


def test_the_ignored_account_tables_are_the_ones_the_account_restore_writes() -> None:
    assert set(snapshot.ACCOUNT_RESTORE_WRITES) == {'audit_events', 'auth_flows'}
    assert set(snapshot.ACCOUNT_RESTORE_WRITES) <= set(snapshot.COUNT_IGNORE)


def test_a_sign_in_flow_left_after_the_restore_fails_the_account_bar(tmp_path: Path) -> None:
    got = _roundtrip(tmp_path, lambda lib: lib['counts'].update(auth_flows=2))
    assert got['roundtrip_account_restore_writes']['verdict'] == 'fail'
    assert got['roundtrip_account_restore_writes']['k'] == 1
    assert got['roundtrip_account_restore_writes']['listed'] == ['auth_flows']
    assert got['roundtrip_table_count_differences']['verdict'] == 'pass'


def test_an_extra_audit_row_after_the_restore_fails_the_account_bar(tmp_path: Path) -> None:
    got = _roundtrip(
        tmp_path, lambda lib: lib['counts'].update(audit_events=lib['counts']['audit_events'] + 1)
    )
    assert got['roundtrip_account_restore_writes']['verdict'] == 'fail'
    assert got['roundtrip_account_restore_writes']['listed'] == ['audit_events']


def test_no_audit_row_written_by_the_restore_fails_the_account_bar(tmp_path: Path) -> None:
    got = _roundtrip(
        tmp_path, lambda lib: lib['counts'].update(audit_events=lib['counts']['audit_events'] - 1)
    )
    assert got['roundtrip_account_restore_writes']['listed'] == ['audit_events']

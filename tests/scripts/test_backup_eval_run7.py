"""The chapter 11 kit after the gate's seventh run: the account restore's own writes, the bucket object put back, a
walk slug that fits (lane EK11).

Every expected value is written out by hand. Nothing here needs docker.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import backup_eval as kit
from scripts.bench.backup_eval_rows import rows_repo, rows_restore, snapshot
from tests.scripts._backup_eval_fakes import BUCKET_KEY, BUCKET_SHA, Repo, World, bucket_ctx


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


def _bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any
) -> tuple[Repo, dict[str, str]]:
    world = Repo()
    ctx = bucket_ctx(world, tmp_path, monkeypatch, named=True, **options)
    return world, {v['bar']: v['verdict'] for v in rows_repo.row_bucket(ctx)}


def test_the_bucket_row_puts_the_deleted_object_back_and_verifies_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, got = _bucket(tmp_path, monkeypatch)
    source = tmp_path / 'sources' / f'{BUCKET_SHA}.jpg'
    assert world.bucket_calls == [
        ['rm-object', BUCKET_KEY],
        ['put-object', BUCKET_KEY, str(source)],
    ]
    assert got['bucket_key_restored'] == 'pass'


def test_a_verify_still_red_after_the_put_fails_the_restored_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, got = _bucket(tmp_path, monkeypatch, put_restores=False)
    assert [b for b, v in got.items() if v == 'fail'] == ['bucket_key_restored']


def test_the_bucket_row_refuses_before_deleting_when_no_file_of_the_work_folder_is_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = Repo()
    ctx = bucket_ctx(world, tmp_path, monkeypatch, named=True, source=b'other bytes')
    with pytest.raises(SystemExit):
        rows_repo.row_bucket(ctx)
    assert world.bucket_calls == []
    world = Repo()
    ctx = bucket_ctx(world, tmp_path / 'none', monkeypatch, named=True, source=None)
    with pytest.raises(SystemExit):
        rows_repo.row_bucket(ctx)
    assert world.bucket_calls == []


def test_the_bucket_row_refuses_without_its_put_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = Repo()
    ctx = bucket_ctx(world, tmp_path, monkeypatch, named=True)
    ctx.options.bucket_put_cmd = ''
    with pytest.raises(SystemExit):
        rows_repo.row_bucket(ctx)
    assert world.bucket_calls == []


def test_the_put_command_is_documented_in_the_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        kit.build_parser().parse_args(['--help'])
    out = ' '.join(capsys.readouterr().out.split())
    assert '--bucket-put-cmd' in out
    assert 'SHA-256' in out

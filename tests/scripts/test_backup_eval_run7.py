"""The chapter 11 kit after the gate's seventh run: the account restore's own writes, the bucket object put back, a
walk slug that fits (lane EK11).

Every expected value is written out by hand. Nothing here needs docker.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import backup_eval as kit
from scripts.bench.backup_eval_rows import context as cx, rows_repo, rows_restore, snapshot
from scripts.bench.backup_eval_rows.stack import StackError
from src.config.projects import PROJECT_SLUG_MAX_LEN, is_valid_slug
from src.db.repos import backup_accounts
from src.domain import access
from tests.scripts._backup_eval_fakes import (
    BUCKET_KEY,
    BUCKET_SHA,
    Repo,
    World,
    bucket_ctx,
    make_ctx,
    make_stack,
)


if TYPE_CHECKING:
    from collections.abc import Callable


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


def _audit(lib: dict[str, Any], grew: int, kinds: list[str]) -> None:
    lib['counts']['audit_events'] += grew - 1  # the fake restore already added one row
    lib['new_audit_kinds'] = kinds


def test_an_extra_audit_row_after_the_restore_fails_the_account_bar(tmp_path: Path) -> None:
    got = _roundtrip(tmp_path, lambda lib: _audit(lib, 2, ['session_revoked', 'session_revoked']))
    assert got['roundtrip_account_restore_writes']['listed'] == ['audit_events']


def test_an_audit_row_of_another_kind_fails_the_account_bar(tmp_path: Path) -> None:
    got = _roundtrip(tmp_path, lambda lib: _audit(lib, 1, ['sign_in']))
    assert got['roundtrip_account_restore_writes']['listed'] == ['audit_events']


def test_a_restore_that_ended_no_session_adds_no_audit_row_and_passes(tmp_path: Path) -> None:
    got = _roundtrip(tmp_path, lambda lib: _audit(lib, 0, []))
    assert got['roundtrip_account_restore_writes']['verdict'] == 'pass'


def test_an_audit_log_that_shrank_fails_the_account_bar(tmp_path: Path) -> None:
    got = _roundtrip(tmp_path, lambda lib: _audit(lib, -1, []))
    assert got['roundtrip_account_restore_writes']['listed'] == ['audit_events']


def test_the_documented_audit_kind_is_the_one_the_account_restore_writes() -> None:
    assert snapshot.RESTORE_AUDIT_KINDS == (backup_accounts.RESTORE_AUDIT_KIND,)
    assert backup_accounts.RESTORE_AUDIT_KIND in access.AUDIT_KINDS


def test_the_walk_stamp_is_base_36_by_the_divmod_rule() -> None:
    assert [cx.base36(n) for n in (0, 35, 36, 1_780_000_000)] == ['0', 'z', '10', 'tfrksg']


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


def _walk_slug(tmp_path: Path, run_stamp: int, target: str, index: int) -> str:
    ctx = make_ctx(
        make_stack(tmp_path), tmp_path, walk_cmd=f'walk.sh --project {cx.WALK_PROJECT_TEMPLATE}'
    )
    ctx.run_stamp = run_stamp
    argv = cx.walk_argv(ctx, target, index)
    return argv[argv.index('--project') + 1]


def test_the_longest_slug_the_walk_derives_fits_the_products_slug_limit(tmp_path: Path) -> None:
    script = Path(__file__).parents[2] / 'scripts' / 'release' / 'acceptance_phases_import.sh'
    suffixes = set(re.findall(r'\$\{SLUG\}-([a-z0-9]+)"', script.read_text()))
    assert {'src2', 'combined'} <= suffixes
    for target in ('local', 's3'):
        for index in (0, 1, 35):
            base = _walk_slug(tmp_path, 2_100_000_000, target, index)
            for suffix in suffixes:
                derived = f'{base}-{suffix}'
                assert len(derived) <= PROJECT_SLUG_MAX_LEN, derived
                assert is_valid_slug(derived), derived


def test_the_walk_stamp_differs_by_run_and_by_target(tmp_path: Path) -> None:
    slugs = {
        _walk_slug(tmp_path, stamp, 'local', index)
        for stamp in (1_796_393_663, 1_796_393_664)
        for index in (0, 1)
    }
    assert len(slugs) == 4


def test_a_target_index_past_the_stamp_s_one_character_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StackError, match='target'):
        _walk_slug(tmp_path, 1_796_393_663, 'local', 36)

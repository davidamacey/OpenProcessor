"""`./openprocessor storage move`: the shell half of the move of a local store into a bucket.

The Python half (scripts/storage/move.py) is tested in tests/scripts/test_storage_move.py; here the docker
shim answers for it. What this half owes: stop the stack before the copy, change nothing unless the Python
half finished clean, write `.env` and the key files only then, start the stack again, and keep the installer's
refusal of every other storage change.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import PROJECT, REPO_ROOT
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

KEY_ID = 'AKIATESTKEYID0000002'
SECRET = 'testSecretKeyValueNeverPrinted9876543210'
SUMMARY = '{"files": 3, "total_bytes": 30, "skipped": 0, "copied": 3, "already_there": 0, "verified": 3, "switched": true}'
SWITCH_LINES = (
    'ENV OP_STORAGE_URL=s3://photos',
    'ENV OP_STORAGE_S3_ENDPOINT=https://s3.example',
    'ENV OP_STORAGE_S3_ALLOW_HTTP=false',
    'ENV OP_STORAGE_S3_REGION=eu-west-1',
    'STATE OP_STORAGE_URL=s3://photos',
    'STATE OP_STORAGE_S3_ENDPOINT=https://s3.example',
    'STATE OP_STORAGE_S3_ALLOW_HTTP=false',
    'STATE OP_STORAGE_S3_REGION=eu-west-1',
)
MOVE = ['storage', 'move', '--to', 's3://photos', '--storage-endpoint', 'https://s3.example']


def _answer(shimmed: Shimmed, lines: tuple[str, ...] = SWITCH_LINES, rc: int = 0) -> None:
    shimmed.flag('allow_mutations')
    shimmed.flag('storage_move_out', SUMMARY + '\n' + '\n'.join(lines) + '\n')
    shimmed.flag('storage_move_rc', str(rc))


def _env(inst: Path) -> str:
    return (inst / '.env').read_text()


def _calls(shimmed: Shimmed) -> list[str]:
    return shimmed.mutating_docker_calls()


def _index(calls: list[str], needle: str) -> int:
    return next(i for i, call in enumerate(calls) if needle in call)


def _keys(root: Path) -> tuple[Path, Path]:
    key_id, secret = root / 'move_key_id', root / 'move_secret'
    key_id.write_text(KEY_ID)
    secret.write_text(SECRET)
    key_id.chmod(0o600)
    secret.chmod(0o600)
    return key_id, secret


def test_without_yes_the_python_half_counts_and_nothing_stops_or_changes(
    shimmed: Shimmed, inst: Path
) -> None:
    _answer(shimmed, rc=2)
    before = _env(inst)

    done = cli(shimmed, inst, *MOVE)

    assert done.returncode == 2
    calls = _calls(shimmed)
    run = calls[_index(calls, 'scripts.storage.move')]
    assert '--yes' not in run
    assert '--dry-run' not in run
    assert not any(' stop' in c or ' up ' in c for c in calls)
    assert _env(inst) == before


def test_dry_run_is_forwarded_and_changes_nothing(shimmed: Shimmed, inst: Path) -> None:
    _answer(shimmed)
    before = _env(inst)

    done = cli(shimmed, inst, *MOVE, '--dry-run')

    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    assert '--dry-run' in calls[_index(calls, 'scripts.storage.move')]
    assert not any(' stop' in c for c in calls)
    assert _env(inst) == before


def test_yes_stops_the_stack_then_copies_then_switches_env_then_starts_again(
    shimmed: Shimmed, inst: Path
) -> None:
    _answer(shimmed)
    shimmed.flag('api_container')
    shimmed.flag('api-py_container')

    done = cli(shimmed, inst, *MOVE, '--storage-region', 'eu-west-1', '--yes')

    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    stop = _index(calls, ' stop')
    run = _index(calls, 'scripts.storage.move')
    up = max(i for i, c in enumerate(calls) if ' up ' in c)
    assert stop < run < up
    assert '--yes' in calls[run]
    env = _env(inst)
    managed = (inst / '.install' / 'managed.env').read_text()
    assert 'OP_STORAGE_URL=s3://photos\n' in env  # a starter name lives in .env only
    assert 'OP_STORAGE_URL' not in managed
    assert (
        'OP_STORAGE_S3_ENDPOINT=https://s3.example\n' in managed
    )  # the rest is computed: managed.env
    assert 'OP_STORAGE_S3_REGION=eu-west-1\n' in managed
    assert re.search(r'^OP_STORAGE_S3_ALLOW_HTTP=false$', managed, re.MULTILINE)
    assert 'OP_STORAGE_S3_' not in env
    said = done.stdout + done.stderr
    assert 'is kept until you remove it yourself' in said


def test_a_stack_that_was_not_running_is_not_started(shimmed: Shimmed, inst: Path) -> None:
    _answer(shimmed)

    done = cli(shimmed, inst, *MOVE, '--yes')

    assert done.returncode == 0, done.stderr
    assert not any(' up ' in c for c in _calls(shimmed))


def test_a_failed_move_changes_nothing_and_starts_the_stack_on_its_local_store(
    shimmed: Shimmed, inst: Path
) -> None:
    _answer(shimmed, lines=(), rc=1)
    shimmed.flag('api_container')
    shimmed.flag('api-py_container')
    before = _env(inst)

    done = cli(shimmed, inst, *MOVE, '--yes')

    assert done.returncode == 1
    assert _env(inst) == before
    calls = _calls(shimmed)
    assert _index(calls, ' stop') < _index(calls, 'scripts.storage.move') < _index(calls, ' up ')
    assert 'stays on its local store' in done.stdout + done.stderr


def test_switch_lines_are_not_applied_when_the_python_half_failed(
    shimmed: Shimmed, inst: Path
) -> None:
    # A half that printed its lines and then failed must not switch anything.
    _answer(shimmed, rc=1)
    before = _env(inst)

    done = cli(shimmed, inst, *MOVE, '--yes')

    assert done.returncode == 1
    assert _env(inst) == before


def test_a_state_line_that_differs_from_its_env_line_stops_the_switch(
    shimmed: Shimmed, inst: Path
) -> None:
    lines = tuple(
        line.replace('STATE OP_STORAGE_URL=s3://photos', 'STATE OP_STORAGE_URL=s3://other')
        for line in SWITCH_LINES
    )
    _answer(shimmed, lines=lines)
    before = _env(inst)

    done = cli(shimmed, inst, *MOVE, '--yes')

    assert done.returncode == 1
    assert _env(inst) == before


def test_key_files_are_mounted_not_passed_and_written_only_after_a_clean_move(
    shimmed: Shimmed, inst: Path, tmp_path: Path
) -> None:
    key_id, secret = _keys(tmp_path)
    _answer(shimmed)

    done = cli(
        shimmed,
        inst,
        *MOVE,
        '--storage-access-key-id-file',
        str(key_id),
        '--storage-secret-key-file',
        str(secret),
        '--yes',
    )

    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    run = calls[_index(calls, 'scripts.storage.move')]
    assert f'-v {key_id}:/run/storage_move/access_key_id:ro' in run
    assert '--access-key-id-file /run/storage_move/access_key_id' in run
    assert KEY_ID not in ' '.join(calls) + done.stdout + done.stderr
    assert SECRET not in ' '.join(calls) + done.stdout + done.stderr
    written = inst / 'secrets' / 'storage_s3'
    assert (written / 'access_key_id').read_text() == KEY_ID
    assert (written / 'secret_access_key').read_text() == SECRET
    assert (written / 'secret_access_key').stat().st_mode & 0o777 == 0o600


def test_a_failed_move_writes_no_key_file(shimmed: Shimmed, inst: Path, tmp_path: Path) -> None:
    key_id, secret = _keys(tmp_path)
    _answer(shimmed, lines=(), rc=1)
    written = inst / 'secrets' / 'storage_s3' / 'access_key_id'
    written.parent.mkdir(parents=True, exist_ok=True)
    written.write_text('the-old-key')
    before = 'the-old-key'

    done = cli(
        shimmed,
        inst,
        *MOVE,
        '--storage-access-key-id-file',
        str(key_id),
        '--storage-secret-key-file',
        str(secret),
        '--yes',
    )

    assert done.returncode == 1
    assert written.read_text() == before


@pytest.mark.parametrize(
    ('args', 'sentence'),
    [
        (['storage', 'move', '--to', 'photos'], '--to must be s3://<bucket>'),
        (['storage', 'move', '--to', 's3://a/b'], '--to must be s3://<bucket>'),
        (['storage', 'move'], '--to must be s3://<bucket>'),
        ([*MOVE, '--storage-access-key-id-file', '/x'], 'both'),
        ([*MOVE, '--yes', '--dry-run'], 'cannot go together'),
        ([*MOVE, '--bogus'], "unknown option '--bogus'"),
        (
            ['storage', 'move', '--to', 's3://photos', '--storage-endpoint', 'ftp://x'],
            'http(s) URL',
        ),
        (['storage', 'copy'], 'usage: openprocessor storage move'),
    ],
)
def test_a_bad_command_line_is_refused_before_anything_runs(
    shimmed: Shimmed, inst: Path, args: list[str], sentence: str
) -> None:
    _answer(shimmed)

    done = cli(shimmed, inst, *args)

    assert done.returncode == 2
    assert sentence in done.stdout + done.stderr
    assert _calls(shimmed) == []


def test_a_plain_http_endpoint_needs_consent(shimmed: Shimmed, inst: Path) -> None:
    _answer(shimmed)
    plain = [
        'storage',
        'move',
        '--to',
        's3://photos',
        '--storage-endpoint',
        'http://s3.example:9000',
    ]

    refused = cli(shimmed, inst, *plain, '--yes')
    assert refused.returncode == 2
    assert 'OP_ALLOW_HTTP_STORAGE=1' in refused.stdout + refused.stderr
    assert _calls(shimmed) == []

    allowed = cli(shimmed, inst, *plain, '--dry-run', OP_ALLOW_HTTP_STORAGE='1')
    assert allowed.returncode == 0, allowed.stderr
    calls = _calls(shimmed)
    assert '--allow-http' in calls[_index(calls, 'scripts.storage.move')]


def test_a_store_already_in_a_bucket_is_refused_without_stopping_anything(
    shimmed: Shimmed, inst: Path
) -> None:
    _answer(shimmed)
    with (inst / '.env').open('a') as fh:
        fh.write('\nOP_STORAGE_URL=s3://already\n')

    done = cli(shimmed, inst, *MOVE, '--yes')

    assert done.returncode == 2
    assert 'already in a bucket' in done.stdout + done.stderr
    assert _calls(shimmed) == []


def test_the_storage_lib_ships_in_the_release_and_is_dispatched() -> None:
    manifest = (REPO_ROOT / 'release-manifest.txt').read_text().split()
    assert 'scripts/lib/cli_storage.sh' in manifest
    assert (REPO_ROOT / 'scripts/lib/cli_storage.sh').is_file()
    cli_text = (REPO_ROOT / 'openprocessor').read_text()
    assert 'load_cli_storage_lib' in cli_text
    assert 'cmd_storage "$@"' in cli_text


def test_the_python_half_is_in_the_api_image() -> None:
    assert 'COPY --chown=appuser:appuser scripts/storage/' in (REPO_ROOT / 'Dockerfile').read_text()


def test_a_person_value_of_a_computed_storage_name_does_not_hide_the_switch(
    shimmed: Shimmed, inst: Path
) -> None:
    """A computed name goes to managed.env and its old line leaves .env, where it would win over the new value."""
    _answer(shimmed)
    with (inst / '.env').open('a') as fh:
        fh.write('OP_STORAGE_S3_REGION=us-east-1\n')

    done = cli(shimmed, inst, *MOVE, '--yes')

    assert done.returncode == 0, done.stderr
    assert 'OP_STORAGE_S3_REGION' not in _env(inst)
    assert 'OP_STORAGE_S3_REGION=eu-west-1\n' in (inst / '.install' / 'managed.env').read_text()


def test_a_container_still_running_after_the_stop_refuses_the_move(
    shimmed: Shimmed, inst: Path
) -> None:
    # A one-off `compose run` (a purge, a backup) is not stopped by `compose stop`.
    _answer(shimmed)
    shimmed.flag('api_container')
    shimmed.flag('api-py_container')
    shimmed.containers([(PROJECT, str(inst), f'{PROJECT}-run-1', '', 'faces')])
    before = _env(inst)

    done = cli(shimmed, inst, *MOVE, '--yes')

    assert done.returncode == 1
    calls = _calls(shimmed)
    assert not any('scripts.storage.move' in c for c in calls)
    assert any(' up ' in c for c in calls)
    assert _env(inst) == before
    assert 'still running' in done.stdout + done.stderr


def test_a_relative_key_file_path_is_mounted_by_its_absolute_path(
    shimmed: Shimmed, inst: Path
) -> None:
    key_id, secret = _keys(shimmed.root)
    _answer(shimmed)

    done = cli(
        shimmed,
        inst,
        *MOVE,
        '--storage-access-key-id-file',
        key_id.name,
        '--storage-secret-key-file',
        secret.name,
        '--yes',
    )

    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    run = calls[_index(calls, 'scripts.storage.move')]
    assert f'-v {key_id.resolve()}:/run/storage_move/access_key_id:ro' in run
    assert (inst / 'secrets' / 'storage_s3' / 'access_key_id').read_text() == KEY_ID


@pytest.mark.parametrize('bad', ['a:b', 'a,b'])
def test_a_key_file_path_with_a_mount_separator_is_refused(
    shimmed: Shimmed, inst: Path, tmp_path: Path, bad: str
) -> None:
    _answer(shimmed)
    folder = tmp_path / bad
    folder.mkdir()
    key_id, secret = _keys(folder)

    done = cli(
        shimmed,
        inst,
        *MOVE,
        '--storage-access-key-id-file',
        str(key_id),
        '--storage-secret-key-file',
        str(secret),
        '--yes',
    )

    assert done.returncode == 2
    assert _calls(shimmed) == []


UUID = r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'


def _run_line(shimmed: Shimmed) -> str:
    calls = _calls(shimmed)
    return calls[_index(calls, 'scripts.storage.move')]


def test_yes_gives_the_python_half_one_install_id_and_keeps_it_for_a_resume(
    shimmed: Shimmed, inst: Path
) -> None:
    _answer(shimmed, rc=1)
    shimmed.flag('api_container')
    shimmed.flag('api-py_container')

    first = cli(shimmed, inst, *MOVE, '--yes')
    stored = (inst / '.install' / 'install_id').read_text().strip()
    first_line = _run_line(shimmed)
    second = cli(shimmed, inst, *MOVE, '--yes')

    assert first.returncode == 1
    assert second.returncode == 1
    assert re.fullmatch(UUID, stored)
    assert f'--install-id {stored}' in first_line
    assert (inst / '.install' / 'install_id').read_text().strip() == stored


def test_a_dry_run_passes_an_id_but_stores_none(shimmed: Shimmed, inst: Path) -> None:
    _answer(shimmed)

    done = cli(shimmed, inst, *MOVE, '--dry-run')

    assert done.returncode == 0, done.stderr
    assert re.search(rf'--install-id {UUID}', _run_line(shimmed))
    assert not (inst / '.install' / 'install_id').exists()

"""The restic client against a fake restic process (tests/backup/fake_restic.py).

The fake records each call's argument list and its restic variables and plays back JSON lines and an exit
code, so what the client builds and how it reads the exit codes (restic 0.20.0 scripting page,
https://restic.readthedocs.io/en/stable/075_scripting.html) is checked without a repository.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

from src.clients import restic
from src.clients.restic import (
    RepositoryLockedError,
    RepositoryMissingError,
    ResticClient,
    ResticFailedError,
    ResticRepo,
    ResticTimeoutError,
    WrongPasswordError,
)


FAKE = Path(__file__).with_name('fake_restic.py')
REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET = 'hunter2-secret-value'
SNAP = 'a1b2c3d4e5f60718'
SUMMARY = {
    'message_type': 'summary',
    'snapshot_id': SNAP,
    'data_added': 1234,
    'files_new': 3,
    'files_changed': 1,
    'files_unmodified': 9,
    'total_bytes_processed': 99,
}


class Harness:
    def __init__(self, root: Path, **credentials: str):
        self.root = root
        (root / 'password').write_text('pw-file-content\n', encoding='utf-8')
        files = {}
        for name, value in credentials.items():
            (root / name).write_text(value + '\n', encoding='utf-8')
            files[name] = root / name
        self.repo = ResticRepo(
            repository=str(root),
            password_file=root / 'password',
            cache_dir=root / 'cache',
            credential_files=files,
        )
        self.client = ResticClient(self.repo, binary=str(FAKE), kill_grace_s=0.5)

    def play(self, scenario: dict[str, Any]) -> None:
        (self.root / 'scenario.json').write_text(json.dumps(scenario), encoding='utf-8')

    def calls(self) -> list[dict[str, Any]]:
        lines = (self.root / 'calls.jsonl').read_text(encoding='utf-8').splitlines()
        return [json.loads(line) for line in lines]


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


# ---- the argument list ---------------------------------------------------------------------------------------


def test_backup_paths_builds_a_fixed_argument_list_with_the_host(h: Harness) -> None:
    h.play({'backup': {'stdout': [SUMMARY]}})
    got = h.client.backup_paths(
        ['/data/a', '/data/b'],
        tags=['op', 'run:3f2a-91'],
        parent=SNAP,
        files_from_raw=h.root / 'list0',
        timeout_s=10,
    )
    argv = h.calls()[0]['argv']
    assert argv[0] == 'backup'
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    assert '--json' in argv
    assert [argv[i + 1] for i, a in enumerate(argv) if a == '--tag'] == ['op', 'run:3f2a-91']
    assert argv[argv.index('--parent') + 1] == SNAP
    assert argv[argv.index('--files-from-raw') + 1] == str(h.root / 'list0')
    assert argv[-3:] == ['--', '/data/a', '/data/b']
    assert (got.snapshot_id, got.data_added, got.incomplete) == (SNAP, 1234, False)
    assert got.unreadable == ()


def test_backup_stdin_command_names_the_producer_after_a_double_dash(h: Harness) -> None:
    h.play({'backup': {'stdout': [SUMMARY]}})
    h.client.backup_stdin_command(
        ['pg_dump', '--snapshot=00000003-1', '--format=custom'],
        filename='openprocessor.dump',
        tags=['op', 'db'],
        timeout_s=10,
        producer_env={'PGPASSFILE': '/run/pgpass'},
    )
    call = h.calls()[0]
    argv = call['argv']
    assert argv[argv.index('--stdin-filename') + 1] == 'openprocessor.dump'
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    tail = argv[argv.index('--stdin-from-command') :]
    assert tail == [
        '--stdin-from-command',
        '--',
        'pg_dump',
        '--snapshot=00000003-1',
        '--format=custom',
    ]
    assert call['env']['PGPASSFILE'] == '/run/pgpass'


def test_a_failing_producer_is_a_failure_with_no_snapshot(h: Harness) -> None:
    h.play({'backup': {'exit': 1, 'stderr': ['Fatal: pg_dump exited with status 1']}})
    with pytest.raises(ResticFailedError, match='pg_dump exited') as caught:
        h.client.backup_stdin_command(['pg_dump'], filename='x.dump', tags=['db'], timeout_s=10)
    assert caught.value.exit_code == 1


def test_producer_env_may_not_set_restic_variables(h: Harness) -> None:
    with pytest.raises(ValueError, match='restic variables'):
        h.client.backup_stdin_command(
            ['pg_dump'],
            filename='x.dump',
            tags=['db'],
            timeout_s=10,
            producer_env={'RESTIC_PASSWORD': 'x'},
        )
    assert not (h.root / 'calls.jsonl').exists()


@pytest.mark.parametrize('tag', ['has space', 'a,b', '-x', '', 'x' * 65])
def test_a_tag_that_restic_would_split_or_read_as_a_flag_is_refused(h: Harness, tag: str) -> None:
    with pytest.raises(ValueError, match='tag'):
        h.client.backup_paths(['/data'], tags=[tag], timeout_s=10)


def test_backup_needs_absolute_paths_or_a_list(h: Harness) -> None:
    with pytest.raises(ValueError, match='absolute'):
        h.client.backup_paths(['relative/dir'], tags=['op'], timeout_s=10)
    with pytest.raises(ValueError, match='needs paths'):
        h.client.backup_paths([], tags=['op'], timeout_s=10)


def test_cat_config_and_init(h: Harness) -> None:
    h.play(
        {
            'cat': {'stdout': [{'version': 2, 'id': 'ab12', 'chunker_polynomial': '1f'}]},
            'init': {'stdout': [{'message_type': 'initialized', 'id': 'cd34', 'repository': 'x'}]},
        }
    )
    config = h.client.cat_config(timeout_s=10)
    assert (config.version, config.id) == (2, 'ab12')
    assert h.client.init(timeout_s=10) == 'cd34'
    cat, init = (c['argv'] for c in h.calls())
    assert cat[:2] == ['cat', 'config']
    assert init[:1] == ['init']
    assert init[init.index('--repository-version') + 1] == '2'


# ---- exit codes ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('code', 'error'),
    [
        (10, RepositoryMissingError),
        (11, RepositoryLockedError),
        (12, WrongPasswordError),
        (130, ResticFailedError),
        (1, ResticFailedError),
        (2, ResticFailedError),
        (77, ResticFailedError),
    ],
)
def test_each_documented_exit_code_has_its_own_exception(
    h: Harness, code: int, error: type[restic.ResticError]
) -> None:
    h.play({'cat': {'exit': code, 'stderr': ['Fatal: something']}})
    with pytest.raises(error) as caught:
        h.client.cat_config(timeout_s=10)
    assert type(caught.value) is error
    assert caught.value.exit_code == code


def test_backup_exit_3_returns_the_summary_and_the_unreadable_paths(h: Harness) -> None:
    err = {'message_type': 'error', 'error': {'message': 'permission denied'}, 'during': 'archival'}
    h.play(
        {
            'backup': {
                'exit': 3,
                'stderr': [
                    {**err, 'item': '/data/a/gone.jpg'},
                    {**err, 'item': '/data/a/gone.jpg', 'during': 'scan'},
                    {**err, 'item': '/data/b/locked.jpg'},
                ],
                'stdout': [SUMMARY],
            }
        }
    )
    got = h.client.backup_paths(['/data'], tags=['op'], timeout_s=10)
    assert got.incomplete is True
    assert got.snapshot_id == SNAP
    assert got.unreadable == ('/data/a/gone.jpg', '/data/b/locked.jpg')
    assert got.unreadable_truncated is False


def test_unreadable_paths_are_bounded_and_say_when_cut(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(restic, 'MAX_UNREADABLE', 2)
    errs = [
        {
            'message_type': 'error',
            'error': {'message': 'x'},
            'during': 'archival',
            'item': f'/d/{i}',
        }
        for i in range(5)
    ]
    h.play({'backup': {'exit': 3, 'stderr': errs, 'stdout': [SUMMARY]}})
    got = h.client.backup_paths(['/d'], tags=['op'], timeout_s=10)
    assert got.unreadable == ('/d/0', '/d/1')
    assert got.unreadable_truncated is True


def test_backup_exit_3_without_a_snapshot_is_a_failure(h: Harness) -> None:
    h.play({'backup': {'exit': 3, 'stdout': [{'message_type': 'summary'}]}})
    with pytest.raises(ResticFailedError, match='no snapshot'):
        h.client.backup_paths(['/data'], tags=['op'], timeout_s=10)


def test_backup_exit_0_without_a_summary_is_a_failure(h: Harness) -> None:
    h.play({'backup': {'stdout': [{'message_type': 'status', 'percent_done': 0.5}]}})
    with pytest.raises(ResticFailedError, match='no snapshot'):
        h.client.backup_paths(['/data'], tags=['op'], timeout_s=10)


@pytest.mark.parametrize(
    ('code', 'error'),
    [
        (10, RepositoryMissingError),
        (11, RepositoryLockedError),
        (12, WrongPasswordError),
        (130, ResticFailedError),
        (1, ResticFailedError),
    ],
)
def test_backup_exit_codes_other_than_3_never_return_a_summary(
    h: Harness, code: int, error: type[restic.ResticError]
) -> None:
    h.play({'backup': {'exit': code, 'stdout': [SUMMARY]}})
    with pytest.raises(error) as caught:
        h.client.backup_paths(['/data'], tags=['op'], timeout_s=10)
    assert caught.value.exit_code == code


# ---- bounds ---------------------------------------------------------------------------------------------------


def test_a_stalled_child_is_ended_at_its_timeout(h: Harness) -> None:
    h.play({'cat': {'sleep': 60}})
    started = time.monotonic()
    with pytest.raises(ResticTimeoutError):
        h.client.cat_config(timeout_s=0.5)
    assert time.monotonic() - started < 10


def test_a_child_that_ignores_sigterm_is_killed_after_the_grace_period(h: Harness) -> None:
    h.play({'cat': {'sleep': 60, 'ignore_term': True}})
    started = time.monotonic()
    with pytest.raises(ResticTimeoutError):
        h.client.cat_config(timeout_s=0.5)
    assert time.monotonic() - started < 10


def test_a_line_over_the_bound_is_refused_and_the_child_ended(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(restic, 'MAX_LINE_BYTES', 1024)
    h.play({'cat': {'big_line': 5000, 'sleep': 60}})
    started = time.monotonic()
    with pytest.raises(ResticFailedError, match='line over'):
        h.client.cat_config(timeout_s=30)
    assert time.monotonic() - started < 10


def test_a_stdout_line_that_is_not_json_is_refused(h: Harness) -> None:
    h.play({'cat': {'stdout': ['this is not json']}})
    with pytest.raises(ResticFailedError, match='not JSON'):
        h.client.cat_config(timeout_s=10)


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf'), restic.MAX_TIMEOUT_S + 1])
def test_a_timeout_is_required_and_bounded(h: Harness, bad: float) -> None:
    with pytest.raises(ValueError, match='timeout_s'):
        h.client.cat_config(timeout_s=bad)


def test_there_is_no_default_timeout(h: Harness) -> None:
    with pytest.raises(TypeError):
        h.client.cat_config()  # type: ignore[call-arg]


# ---- progress -------------------------------------------------------------------------------------------------


def _status(i: int) -> dict[str, Any]:
    return {'message_type': 'status', 'percent_done': i / 50}


def test_progress_is_rate_limited(h: Harness) -> None:
    h.play({'backup': {'stdout': [*(_status(i) for i in range(50)), SUMMARY]}})
    seen: list[dict[str, Any]] = []
    h.client.backup_paths(['/d'], tags=['op'], timeout_s=10, on_progress=seen.append)
    assert len(seen) == 1
    seen.clear()
    ResticClient(h.repo, binary=str(FAKE), progress_interval_s=0).backup_paths(
        ['/d'], tags=['op'], timeout_s=10, on_progress=seen.append
    )
    assert len(seen) == 50


def test_a_progress_callback_that_raises_ends_the_child_and_propagates(h: Harness) -> None:
    h.play({'backup': {'stdout': [_status(1), _status(2)], 'sleep': 60}})

    class CancelledError(Exception):
        pass

    def cancel(_: dict[str, Any]) -> None:
        raise CancelledError

    started = time.monotonic()
    with pytest.raises(CancelledError):
        h.client.backup_paths(['/d'], tags=['op'], timeout_s=30, on_progress=cancel)
    assert time.monotonic() - started < 10


# ---- credentials ----------------------------------------------------------------------------------------------


def test_credentials_reach_the_child_only_through_its_environment(tmp_path: Path) -> None:
    h = Harness(tmp_path, AWS_ACCESS_KEY_ID='AKIA-key-id', AWS_SECRET_ACCESS_KEY=SECRET)
    h.play({'cat': {'stdout': [{'version': 2, 'id': 'ab'}]}})
    h.client.cat_config(timeout_s=10)
    call = h.calls()[0]
    assert call['env']['AWS_SECRET_ACCESS_KEY'] == SECRET
    assert call['env']['AWS_ACCESS_KEY_ID'] == 'AKIA-key-id'
    assert call['env']['RESTIC_PASSWORD_FILE'] == str(h.repo.password_file)
    assert call['env']['RESTIC_CACHE_DIR'] == str(h.repo.cache_dir)
    assert 'RESTIC_PASSWORD' not in call['env']
    assert SECRET not in json.dumps(call['argv'])
    assert 'pw-file-content' not in json.dumps(call['argv'])


def test_a_secret_restic_prints_is_not_in_the_raised_message(tmp_path: Path) -> None:
    h = Harness(tmp_path, AWS_SECRET_ACCESS_KEY=SECRET)
    h.play({'cat': {'exit': 1, 'stderr': [f'Fatal: bad request signed with {SECRET}']}})
    with pytest.raises(ResticFailedError) as caught:
        h.client.cat_config(timeout_s=10)
    assert SECRET not in str(caught.value)
    assert '***' in str(caught.value)


def test_a_message_is_bounded(h: Harness) -> None:
    h.play({'cat': {'exit': 1, 'stderr': ['y' * 50_000]}})
    with pytest.raises(ResticFailedError) as caught:
        h.client.cat_config(timeout_s=10)
    assert len(str(caught.value)) < restic.MAX_DETAIL_CHARS + 100


def test_a_missing_password_or_credential_file_refuses_before_the_binary_runs(
    tmp_path: Path,
) -> None:
    h = Harness(tmp_path, AWS_SECRET_ACCESS_KEY=SECRET)
    (tmp_path / 'AWS_SECRET_ACCESS_KEY').unlink()
    with pytest.raises(ResticFailedError, match='AWS_SECRET_ACCESS_KEY'):
        h.client.cat_config(timeout_s=10)
    (tmp_path / 'sub').mkdir()
    other = Harness(tmp_path / 'sub')
    (tmp_path / 'sub' / 'password').unlink()
    with pytest.raises(ResticFailedError, match='password file'):
        other.client.cat_config(timeout_s=10)
    assert not (tmp_path / 'calls.jsonl').exists()


def test_a_repository_string_with_credentials_or_an_unknown_variable_is_refused(
    tmp_path: Path,
) -> None:
    common: dict[str, Any] = {'password_file': tmp_path / 'p', 'cache_dir': tmp_path / 'c'}
    with pytest.raises(restic.ResticError, match='credentials'):
        ResticRepo(repository='rest:https://user:pw@host:8000/repo', **common)
    with pytest.raises(restic.ResticError, match='not supported'):
        ResticRepo(repository='/x', credential_files={'LD_PRELOAD': tmp_path / 'x'}, **common)
    ResticRepo(repository='rest:https://host:8000/repo', **common)
    ResticRepo(repository='s3:s3.amazonaws.com/bucket', **common)


def test_a_binary_that_cannot_start_is_a_failure(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    client = ResticClient(h.repo, binary=str(tmp_path / 'no-such-restic'))
    with pytest.raises(ResticFailedError, match='could not start'):
        client.cat_config(timeout_s=10)


# ---- one runner -----------------------------------------------------------------------------------------------


def test_restic_is_started_only_from_the_client_module() -> None:
    quoted = re.compile(r"""['"]restic['"]""")
    offenders = []
    for folder in ('src', 'scripts'):
        for path in (REPO_ROOT / folder).rglob('*.py'):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel != 'src/clients/restic.py' and quoted.search(path.read_text(encoding='utf-8')):
                offenders.append(rel)
    assert offenders == []

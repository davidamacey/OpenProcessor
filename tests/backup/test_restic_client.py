"""The restic client against a fake restic process (tests/backup/fake_restic.py).

The fake records each call's argument list and its restic variables and plays back JSON lines and an exit
code, so what the client builds and how it reads the exit codes (restic 0.20.0 scripting page,
https://restic.readthedocs.io/en/stable/075_scripting.html) is checked without a repository.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess  # nosec B404 - the tests wrap Popen.wait of the fake restic child
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from src.clients import restic
from src.clients.restic import (
    RepositoryDamagedError,
    RepositoryLockedError,
    RepositoryMissingError,
    ResticClient,
    ResticFailedError,
    ResticRepo,
    ResticTimeoutError,
    RetentionPolicy,
    SourceUnreadableError,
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


# restic 0.20.0's real ``cat config --json`` output (artifacts of the 3 Dec gate, logs/ch11/c11_2_cat_config.log):
# indented over several lines, not one JSON line.
REAL_CAT_CONFIG = (
    '{\n  "version": 2,\n  "id": "<repo id>",\n  "chunker_polynomial": "27c643bda84e7f"\n}'
)


def test_cat_config_reads_the_indented_multi_line_document_restic_prints(h: Harness) -> None:
    h.play({'cat': {'stdout': [REAL_CAT_CONFIG]}})
    config = h.client.cat_config(timeout_s=10)
    assert (config.version, config.id) == (2, '<repo id>')


def test_the_document_commands_accept_any_layout_of_their_json(h: Harness) -> None:
    indented = json.dumps(
        [{'id': 'aaaa1111bbbb2222', 'time': '2026-11-30T03:00:00.123456789+01:00', 'tags': ['op']}],
        indent=2,
    )
    stats = json.dumps({'total_size': 5, 'total_file_count': 2, 'snapshots_count': 1}, indent=4)
    made = json.dumps({'message_type': 'initialized', 'id': 'cd34'}, indent=2)
    h.play(
        {
            'snapshots': {'stdout': [indented]},
            'stats': {'stdout': [stats]},
            'init': {'stdout': [made]},
        }
    )
    assert [s.id for s in h.client.snapshots(timeout_s=10)] == ['aaaa1111bbbb2222']
    assert h.client.stats(timeout_s=10).total_size == 5
    assert h.client.init(timeout_s=10) == 'cd34'


def test_forget_reads_its_document_then_the_lines_that_follow(h: Harness) -> None:
    group = json.dumps([{'keep': [{'id': 'k1'}], 'remove': [{'id': 'r1'}]}], indent=2)
    h.play(
        {
            'forget': {
                'stdout': [
                    group,
                    {'message_type': 'status', 'message': 'pruning'},
                    {'message_type': 'summary'},
                ]
            }
        }
    )
    got = h.client.forget(RetentionPolicy(14, 0, 0), timeout_s=10)
    assert (got.removed, got.kept_count) == (('r1',), 1)


def test_the_json_lines_commands_still_stream_line_by_line(h: Harness) -> None:
    h.play({'backup': {'stdout': [{'message_type': 'status', 'bytes_done': 1}, SUMMARY]}})
    assert h.client.backup_paths(['/d'], tags=['op'], timeout_s=10).snapshot_id == SNAP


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
    with pytest.raises(ResticFailedError, match='over 1024 bytes'):
        h.client.cat_config(timeout_s=30)
    assert time.monotonic() - started < 10


CONFIG = {'cat': {'stdout': [{'version': 2, 'id': 'ab12', 'chunker_polynomial': '1f'}]}}


@pytest.fixture
def group_signals(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, bool]]:
    """Every ``killpg`` the client sends, as ``(signal, child already reaped)``.

    The signal goes out only to a child not yet reaped: a reaped pid may already be another process's.
    """
    sent: list[tuple[int, bool]] = []
    real_killpg = os.killpg

    def spy(pgid: int, sig: int) -> None:
        try:
            os.waitid(os.P_PID, pgid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            sent.append((sig, True))
            return
        sent.append((sig, False))
        real_killpg(pgid, sig)

    monkeypatch.setattr(restic.os, 'killpg', spy)
    return sent


def test_a_child_that_exited_in_time_is_never_signalled_or_called_timed_out(
    h: Harness, monkeypatch: pytest.MonkeyPatch, group_signals: list[tuple[int, bool]]
) -> None:
    # The call is slow to finish after the child is reaped, so its deadline passes meanwhile: a
    # deadline still armed then would signal a pid that may already belong to another process.
    real_wait = subprocess.Popen.wait

    def slow_after_reaping(self: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        code = real_wait(self, timeout)
        if timeout is None:
            time.sleep(2.5)
        return code

    monkeypatch.setattr(subprocess.Popen, 'wait', slow_after_reaping)
    h.play(CONFIG)
    assert h.client.cat_config(timeout_s=2.0).id == 'ab12'
    assert group_signals == []


def test_no_deadline_thread_outlives_a_call(h: Harness) -> None:
    h.play(CONFIG)
    before = set(threading.enumerate())
    h.client.cat_config(timeout_s=30)
    left = [t for t in threading.enumerate() if t not in before and isinstance(t, threading.Timer)]
    assert left == []


def test_a_refused_line_signals_the_child_only_while_it_is_unreaped(
    h: Harness, monkeypatch: pytest.MonkeyPatch, group_signals: list[tuple[int, bool]]
) -> None:
    monkeypatch.setattr(restic, 'MAX_LINE_BYTES', 1024)
    h.play({'cat': {'big_line': 5000, 'sleep': 60}})
    with pytest.raises(ResticFailedError, match='over 1024 bytes'):
        h.client.cat_config(timeout_s=30)
    assert group_signals == [(signal.SIGTERM, False)]


def test_a_stdout_line_that_is_not_json_is_refused(h: Harness) -> None:
    h.play({'cat': {'stdout': ['this is not json']}})
    with pytest.raises(ResticFailedError, match='not JSON'):
        h.client.cat_config(timeout_s=10)


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf'), restic.MAX_TIMEOUT_S + 1])
def test_a_timeout_is_required_and_bounded(h: Harness, bad: float) -> None:
    with pytest.raises(ValueError, match='timeout_s'):
        h.client.cat_config(timeout_s=bad)


def test_there_is_no_default_timeout(h: Harness) -> None:
    no_arguments: dict[str, Any] = {}
    with pytest.raises(TypeError):
        h.client.cat_config(**no_arguments)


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
    # The bench harness runs restic in the worker container to inspect a repository; it is not product code.
    allowed = {'src/clients/restic.py', 'scripts/bench/backup_eval_rows/stack.py'}
    offenders = []
    for folder in ('src', 'scripts'):
        for path in (REPO_ROOT / folder).rglob('*.py'):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel not in allowed and quoted.search(path.read_text(encoding='utf-8')):
                offenders.append(rel)
    assert offenders == []


# ---- reading and changing the repository --------------------------------------------------------------------

SNAPSHOTS = [
    {
        'id': 'aaaa1111bbbb2222',
        'time': '2026-11-30T03:00:01.123456789+01:00',
        'tags': ['op', 'db'],
        'paths': ['/openprocessor.dump'],
        'hostname': 'openprocessor',
    },
    {
        'id': 'cccc3333dddd4444',
        'time': '2026-11-29T03:00:00Z',
        'paths': ['/data'],
        'hostname': 'openprocessor',
    },
]


def test_snapshots_parses_ids_times_tags_and_paths(h: Harness) -> None:
    h.play({'snapshots': {'stdout': [SNAPSHOTS]}})
    got = h.client.snapshots(tags=['op', 'db'], timeout_s=10)
    argv = h.calls()[0]['argv']
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    assert argv[argv.index('--tag') + 1] == 'op,db'
    assert [s.id for s in got] == ['aaaa1111bbbb2222', 'cccc3333dddd4444']
    assert got[0].tags == ('op', 'db')
    assert got[0].paths == ('/openprocessor.dump',)
    assert got[0].time.utcoffset() is not None
    assert got[0].time.hour == 3
    assert got[1].tags == ()


def test_snapshots_of_an_empty_repository_and_a_malformed_answer(h: Harness) -> None:
    h.play({'snapshots': {'stdout': [[]]}})
    assert h.client.snapshots(timeout_s=10) == []
    h.play({'snapshots': {'stdout': [{'not': 'a list'}]}})
    with pytest.raises(ResticFailedError):
        h.client.snapshots(timeout_s=10)
    h.play({'snapshots': {'stdout': [[{'time': '2026-11-30T03:00:00Z'}]]}})
    with pytest.raises(ResticFailedError, match='without an id'):
        h.client.snapshots(timeout_s=10)


def test_ls_returns_nodes_and_refuses_more_than_the_bound(h: Harness) -> None:
    nodes: list[dict[str, Any]] = [{'message_type': 'snapshot', 'id': 'aaaa1111bbbb2222'}]
    nodes += [
        {
            'message_type': 'node',
            'struct_type': 'node',
            'path': f'/d/{i}',
            'type': 'file',
            'size': i,
        }
        for i in range(3)
    ]
    nodes.append({'message_type': 'node', 'path': '/d', 'type': 'dir'})
    h.play({'ls': {'stdout': nodes}})
    got = h.client.ls('aaaa1111bbbb2222', path='/d', recursive=True, max_entries=10, timeout_s=10)
    argv = h.calls()[0]['argv']
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    assert argv[-2:] == ['aaaa1111bbbb2222', '/d']
    assert '--recursive' in argv
    assert [(e.path, e.type, e.size) for e in got] == [
        ('/d/0', 'file', 0),
        ('/d/1', 'file', 1),
        ('/d/2', 'file', 2),
        ('/d', 'dir', None),
    ]
    with pytest.raises(ResticFailedError, match='more than 2'):
        h.client.ls('latest', max_entries=2, timeout_s=10)


def test_a_snapshot_reference_that_could_be_a_flag_is_refused(h: Harness) -> None:
    with pytest.raises(ValueError, match='snapshot'):
        h.client.ls('--help', max_entries=1, timeout_s=10)
    with pytest.raises(ValueError, match='absolute'):
        h.client.dump('latest', 'relative.dump', h.root / 'out', timeout_s=10)


def test_dump_writes_the_target_and_passes_no_json_flag(h: Harness) -> None:
    h.play({'dump': {'write_target': 'dump bytes'}})
    target = h.root / 'scratch.dump'
    h.client.dump('aaaa1111bbbb2222', '/openprocessor.dump', target, timeout_s=10)
    argv = h.calls()[0]['argv']
    assert '--json' not in argv
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    assert argv[argv.index('--target') + 1] == str(target)
    assert argv[-2:] == ['aaaa1111bbbb2222', '/openprocessor.dump']
    assert target.read_text(encoding='utf-8') == 'dump bytes'


def test_a_failed_dump_raises_its_mapped_error(h: Harness) -> None:
    h.play({'dump': {'exit': 12, 'stderr': ['Fatal: wrong password']}})
    with pytest.raises(WrongPasswordError):
        h.client.dump('latest', '/x', h.root / 'out', timeout_s=10)


RESTORED: dict[str, Any] = {
    'message_type': 'summary',
    'total_files': 5,
    'files_restored': 3,
    'files_skipped': 2,
    'bytes_restored': 300,
    'bytes_skipped': 200,
}


def test_restore_argv_and_summary(h: Harness) -> None:
    h.play({'restore': {'stdout': [{'message_type': 'status', 'percent_done': 0.1}, RESTORED]}})
    seen: list[dict[str, Any]] = []
    got = h.client.restore(
        'aaaa1111bbbb2222',
        target=h.root / 'out',
        overwrite='never',
        subfolder='/photos',
        include_file=h.root / 'wanted.txt',
        timeout_s=10,
        on_progress=seen.append,
    )
    argv = h.calls()[0]['argv']
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    assert argv[argv.index('--overwrite') + 1] == 'never'
    assert argv[argv.index('--include-file') + 1] == str(h.root / 'wanted.txt')
    assert argv[argv.index('--target') + 1] == str(h.root / 'out')
    assert argv[-1] == 'aaaa1111bbbb2222:/photos'
    assert (got.files_restored, got.files_skipped, got.bytes_restored) == (3, 2, 300)
    assert len(seen) == 1


def test_restore_has_no_default_overwrite_and_refuses_an_unknown_one(h: Harness) -> None:
    without_overwrite: dict[str, Any] = {'target': h.root, 'timeout_s': 10}
    with pytest.raises(TypeError):
        h.client.restore('latest', **without_overwrite)
    unknown: dict[str, Any] = {'target': h.root, 'overwrite': 'sometimes', 'timeout_s': 10}
    with pytest.raises(ValueError, match='overwrite'):
        h.client.restore('latest', **unknown)


def test_restore_without_a_summary_is_a_failure(h: Harness) -> None:
    h.play({'restore': {'stdout': []}})
    with pytest.raises(ResticFailedError, match='no summary'):
        h.client.restore('latest', target=h.root, overwrite='never', timeout_s=10)


def test_check_reads_the_rotating_group_and_returns_a_clean_summary(h: Harness) -> None:
    clean = {
        'message_type': 'summary',
        'num_errors': 0,
        'broken_packs': None,
        'suggest_prune': True,
    }
    h.play({'check': {'stdout': [clean]}})
    got = h.client.check(read_data_subset=(3, 28), timeout_s=10)
    argv = h.calls()[0]['argv']
    assert argv[argv.index('--read-data-subset') + 1] == '3/28'
    assert '--host' not in argv
    assert (got.num_errors, got.broken_packs, got.suggest_prune) == (0, (), True)


def test_check_exit_1_with_error_lines_is_a_damaged_repository(h: Harness) -> None:
    errors = [{'message_type': 'error', 'message': f'pack {i} failed its hash'} for i in range(3)]
    summary = {'message_type': 'summary', 'num_errors': 3, 'broken_packs': ['p1']}
    h.play({'check': {'exit': 1, 'stderr': errors, 'stdout': [summary]}})
    with pytest.raises(RepositoryDamagedError, match='pack 0 failed its hash') as caught:
        h.client.check(timeout_s=10)
    assert caught.value.exit_code == 1


def test_check_exit_1_without_error_lines_is_a_plain_failure(h: Harness) -> None:
    h.play({'check': {'exit': 1, 'stderr': ['Fatal: unable to open index']}})
    with pytest.raises(ResticFailedError) as caught:
        h.client.check(timeout_s=10)
    assert not isinstance(caught.value, RepositoryDamagedError)


def test_check_exit_0_that_counts_errors_is_still_damage(h: Harness) -> None:
    h.play({'check': {'stdout': [{'message_type': 'summary', 'num_errors': 2}]}})
    with pytest.raises(RepositoryDamagedError):
        h.client.check(timeout_s=10)


@pytest.mark.parametrize('subset', [(0, 5), (6, 5), (1, 0)])
def test_check_refuses_a_group_outside_its_range(h: Harness, subset: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match='read_data_subset'):
        h.client.check(read_data_subset=subset, timeout_s=10)


def test_forget_applies_the_policy_to_the_dumps_of_this_host(h: Harness) -> None:
    group = {
        'keep': [{'id': 'k1'}, {'id': 'k2'}],
        'remove': [{'id': 'r1'}],
        'host': 'openprocessor',
    }
    h.play({'forget': {'stdout': [[group], {'message_type': 'summary'}]}})
    got = h.client.forget(RetentionPolicy(14, 8, 0), timeout_s=10)
    argv = h.calls()[0]['argv']
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    assert argv[argv.index('--group-by') + 1] == 'host'
    assert argv[argv.index('--tag') + 1] == 'db'
    assert argv[argv.index('--keep-daily') + 1] == '14'
    assert argv[argv.index('--keep-weekly') + 1] == '8'
    assert '--keep-monthly' not in argv
    assert '--prune' not in argv
    assert (got.removed, got.kept_count) == (('r1',), 2)


def test_forget_exit_3_is_source_unreadable(h: Harness) -> None:
    h.play({'forget': {'exit': 3, 'stderr': ['Warning: could not remove snapshot']}})
    with pytest.raises(SourceUnreadableError) as caught:
        h.client.forget(RetentionPolicy(1, 0, 0), timeout_s=10)
    assert caught.value.exit_code == 3


def test_forget_by_id_and_prune_name_exactly_what_they_remove(h: Harness) -> None:
    h.play({'forget': {}, 'prune': {}})
    h.client.forget_snapshots([SNAP, 'aaaa1111'], timeout_s=10)
    h.client.prune(timeout_s=10)
    assert [c['argv'] for c in h.calls()] == [
        ['forget', SNAP, 'aaaa1111'],
        ['prune', '--max-unused', '0'],
    ]
    with pytest.raises(ValueError, match='snapshot'):
        h.client.forget_snapshots([], timeout_s=10)
    with pytest.raises(ValueError, match='not a snapshot id'):
        h.client.forget_snapshots(['--prune'], timeout_s=10)


def test_a_forget_by_id_that_removes_nothing_is_a_failure(h: Harness) -> None:
    h.play({'forget': {'exit': 3}})
    with pytest.raises(SourceUnreadableError):
        h.client.forget_snapshots(['aaaa1111'], timeout_s=10)


def test_backup_is_the_only_call_where_exit_3_is_not_an_error_of_its_own(h: Harness) -> None:
    h.play({'stats': {'exit': 3}})
    with pytest.raises(ResticFailedError) as caught:
        h.client.stats(timeout_s=10)
    assert not isinstance(caught.value, SourceUnreadableError)


@pytest.mark.parametrize('counts', [(0, 0, 0), (-1, 1, 1), (1, 1001, 0)])
def test_a_retention_policy_that_keeps_nothing_or_is_out_of_range_is_refused(
    counts: tuple[int, int, int],
) -> None:
    with pytest.raises(ValueError, match='retention policy'):
        RetentionPolicy(*counts)


def test_stats(h: Harness) -> None:
    h.play(
        {'stats': {'stdout': [{'total_size': 1000, 'total_file_count': 7, 'snapshots_count': 2}]}}
    )
    got = h.client.stats(timeout_s=10)
    argv = h.calls()[0]['argv']
    assert argv[argv.index('--host') + 1] == 'openprocessor'
    assert argv[argv.index('--mode') + 1] == 'raw-data'
    assert (got.total_size, got.total_file_count, got.snapshots_count) == (1000, 7, 2)
    with pytest.raises(ValueError, match='stats mode'):
        h.client.stats(mode='bogus', timeout_s=10)


def test_every_call_that_reads_or_writes_snapshots_carries_the_fixed_host(h: Harness) -> None:
    h.play(
        {
            'backup': {'stdout': [SUMMARY]},
            'snapshots': {'stdout': [[]]},
            'ls': {},
            'dump': {},
            'restore': {'stdout': [RESTORED]},
            'forget': {'stdout': [[]]},
            'stats': {'stdout': [{}]},
        }
    )
    c = h.client
    c.backup_paths(['/d'], tags=['op'], timeout_s=10)
    c.backup_stdin_command(['pg_dump'], filename='a.dump', tags=['db'], timeout_s=10)
    c.snapshots(timeout_s=10)
    c.ls('latest', max_entries=5, timeout_s=10)
    c.dump('latest', '/a.dump', h.root / 'o', timeout_s=10)
    c.restore('latest', target=h.root, overwrite='never', timeout_s=10)
    c.forget(RetentionPolicy(1, 0, 0), timeout_s=10)
    c.stats(timeout_s=10)
    calls = h.calls()
    assert [call['argv'][0] for call in calls] == [
        'backup', 'backup', 'snapshots', 'ls', 'dump', 'restore', 'forget', 'stats',
    ]  # fmt: skip
    for call in calls:
        argv = call['argv']
        assert argv[argv.index('--host') + 1] == 'openprocessor', argv[0]

"""`openprocessor backup ...` against the docker shim: the shell half of the library backup.

The server half (scripts/backup/cli.py) runs inside backup-worker; here the shim records the
`docker compose run` it would be given. Docs: https://docs.docker.com/reference/cli/docker/compose/run/.
"""

from __future__ import annotations

import os
import pty
import select
import stat
import subprocess
import time
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import REPO_ROOT
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

PY = 'run --rm -T backup-worker python -m scripts.backup.cli'
PY_ONLINE = 'run --rm --no-deps -T backup-worker python -m scripts.backup.cli'


def _calls(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.log.read_text().splitlines() if ln.startswith('docker compose')]


def _flags(shimmed: Shimmed, *, api: bool = True) -> None:
    """Mutations allowed; the API container runs (and the shim's curl answers) unless `api` is off."""
    shimmed.flag('allow_mutations')
    if api:
        shimmed.flag('api_container')


def cli_tty(
    shimmed: Shimmed, inst: Path, args: list[str], answers: list[tuple[bytes, str]]
) -> tuple[int, str, str]:
    """Run the CLI on a pseudo-terminal (its controlling terminal); each time a prompt marker
    appears, type its answer. Output and errors arrive together on the terminal.

    The terminal is made by `setsid --ctty` in a spawned child. The test process is never forked: a fork of
    an xdist worker copies its threads and its channel to the controller, and a child that failed to exec
    would go on running the worker's tests on that channel."""
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        ['setsid', '--ctty', '--wait', str(inst / 'openprocessor'), *args],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        cwd=str(shimmed.root),
        env=shimmed.env(),
        close_fds=True,
    )
    os.close(slave)
    seen = b''
    everything = b''
    given = 0
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if not ready:
            continue
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        seen += chunk
        everything += chunk
        while given < len(answers) and answers[given][0] in seen:
            os.write(master, answers[given][1].encode() + b'\n')
            seen = seen.replace(answers[given][0], b'', 1)
            given += 1
    try:
        code = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = proc.wait()
    finally:
        os.close(master)
    return code, everything.decode(errors='replace'), ''


def test_the_terminal_helper_never_forks_the_test_process(
    shimmed: Shimmed, inst: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork of an xdist worker that failed to exec would run the worker's tests on its channel."""

    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError('the test process was forked')

    monkeypatch.setattr(os, 'fork', refuse)
    monkeypatch.setattr(os, 'forkpty', refuse)
    _flags(shimmed)
    rc, out, _ = cli_tty(shimmed, inst, ['backup', 'init'], [])
    assert rc == 0, out


# ---- init -------------------------------------------------------------------------------------


def test_init_makes_the_secrets_once_and_runs_the_server_half(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    password = inst / 'secrets' / 'backup' / 'local' / 'repository_password'
    scratch = inst / 'secrets' / 'backup' / 'verify_db_password'
    assert cli(shimmed, inst, 'backup', 'init').returncode == 0
    first = (password.read_text(), scratch.read_text())
    assert len(first[0]) == 44
    assert stat.S_IMODE(password.stat().st_mode) == 0o600
    assert cli(shimmed, inst, 'backup', 'init').returncode == 0
    assert (password.read_text(), scratch.read_text()) == first
    assert sum(f'{PY} init' in c for c in _calls(shimmed)) == 2
    assert all(first[0] not in line for line in shimmed.log.read_text().splitlines())


# ---- target add -------------------------------------------------------------------------------


def test_target_add_keeps_every_secret_out_of_argv_and_history(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed)
    repo = 's3:s3.example.com/bucket'
    rc, _out, err = cli_tty(
        shimmed,
        inst,
        ['backup', 'target', 'add', 'cloud', '--repository', repo],
        [
            (b'input hidden): ', 'pw-secret-1'),
            (b'input hidden): ', 'AKIAKEYSECRET'),
            (b'input hidden): ', 'S3SECRETSECRET'),
        ],
    )
    assert rc == 0, err
    folder = inst / 'secrets' / 'backup' / 'cloud'
    assert (folder / 'repository_password').read_text() == 'pw-secret-1'
    assert (folder / 'AWS_ACCESS_KEY_ID').read_text() == 'AKIAKEYSECRET'
    assert (folder / 'AWS_SECRET_ACCESS_KEY').read_text() == 'S3SECRETSECRET'
    assert stat.S_IMODE((folder / 'AWS_SECRET_ACCESS_KEY').stat().st_mode) == 0o600
    log = shimmed.log.read_text()
    for secret in ('pw-secret-1', 'AKIAKEYSECRET', 'S3SECRETSECRET'):
        assert secret not in log
    assert f'{PY} target add cloud --repository {repo}' in log
    assert not (shimmed.home / '.bash_history').exists()


def test_a_failed_add_removes_the_secrets_it_wrote(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    shimmed.flag('backup_cli_fail')
    rc, _out, _err = cli_tty(
        shimmed,
        inst,
        ['backup', 'target', 'add', 'nas', '--repository', '/backup/local/nas'],
        [(b'input hidden): ', 'pw')],
    )
    assert rc != 0
    assert not (inst / 'secrets' / 'backup' / 'nas').exists()


def test_a_repository_url_with_a_login_is_refused(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    done = cli(
        shimmed, inst, 'backup', 'target', 'add', 'rest1', '--repository', 'rest:https://u:p@h/r'
    )
    assert done.returncode == 2
    assert not (inst / 'secrets' / 'backup' / 'rest1').exists()
    assert not _calls(shimmed)


def test_a_bad_target_name_is_refused(shimmed: Shimmed, inst: Path) -> None:
    done = cli(shimmed, inst, 'backup', 'target', 'add', 'Bad Name', '--repository', 's3:h/b')
    assert done.returncode == 2


# ---- online and offline -----------------------------------------------------------------------


def test_now_goes_through_the_api_server_half_without_other_services(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed)
    done = cli(shimmed, inst, 'backup', 'now', '--target', 'local')
    assert done.returncode == 0, done.stderr
    assert any(f'{PY_ONLINE} now --target local' in c for c in _calls(shimmed))
    assert not any(' up ' in c for c in _calls(shimmed))


def test_the_api_key_reaches_the_server_half_by_name_and_never_by_value(
    shimmed: Shimmed, inst: Path
) -> None:
    """`docker compose run -e NAME` takes the value from the caller's environment
    (https://docs.docker.com/reference/cli/docker/compose/run/): the key never shows in argv or the log."""
    _flags(shimmed)
    secret = 'sentinel-never-logged'
    done = cli(shimmed, inst, 'backup', 'now', '--target', 'local', OP_API_KEY=secret)
    assert done.returncode == 0, done.stderr
    assert any(
        'run --rm --no-deps -T -e OP_API_KEY backup-worker python' in c for c in _calls(shimmed)
    )
    assert secret not in shimmed.log.read_text()
    assert secret not in done.stdout + done.stderr


def test_without_a_key_in_the_shell_nothing_is_passed(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    assert cli(shimmed, inst, 'backup', 'now', '--target', 'local').returncode == 0
    assert not any('OP_API_KEY' in c for c in _calls(shimmed))


def test_offline_is_refused_while_the_api_answers(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    done = cli(shimmed, inst, 'backup', 'now', '--offline')
    assert done.returncode == 2
    assert 'second runner' in done.stderr + done.stdout
    assert not (shimmed.state / 'mutations.log').exists()


def test_online_is_refused_while_the_api_is_down(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    shimmed.flag('health_down')  # the container runs but nothing answers
    done = cli(shimmed, inst, 'backup', 'now')
    assert done.returncode == 2
    assert '--offline' in done.stderr + done.stdout
    assert not any('scripts.backup.cli' in c for c in _calls(shimmed))


def test_an_offline_backup_starts_the_worker_and_puts_the_stack_back(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed, api=False)
    done = cli(shimmed, inst, 'backup', 'now', '--offline', '--target', 'local')
    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    up = next(i for i, c in enumerate(calls) if c.endswith(' up -d --wait backup-worker'))
    run = next(i for i, c in enumerate(calls) if f'{PY} now --offline --target local' in c)
    stop = next(i for i, c in enumerate(calls) if c.endswith(' stop backup-worker'))
    assert up < run < stop


# ---- restore ----------------------------------------------------------------------------------


def test_restore_without_yes_and_without_a_terminal_changes_nothing(
    shimmed: Shimmed, inst: Path
) -> None:
    done = cli(shimmed, inst, 'backup', 'restore', 'latest')
    assert done.returncode != 0
    assert not (shimmed.state / 'mutations.log').exists()


def test_a_no_at_the_question_changes_nothing(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    rc, out, err = cli_tty(shimmed, inst, ['backup', 'restore', 'latest'], [(b'[y/N] ', 'n')])
    assert rc != 0, err
    assert not any('scripts.backup' in c for c in _calls(shimmed))
    assert 'nothing changed' in out + err


def test_a_yes_at_the_question_restores_through_the_api(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    rc, _out, err = cli_tty(shimmed, inst, ['backup', 'restore', 'latest'], [(b'[y/N] ', 'y')])
    assert rc == 0, err
    assert any(f'{PY_ONLINE} restore latest' in c for c in _calls(shimmed))


def test_the_offline_restore_runs_the_documented_sequence(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed, api=False)
    shimmed.flag('services', 'api\njobs-worker\nbackup-worker\npostgres\nvalkey\n')
    done = cli(
        shimmed,
        inst,
        'backup',
        'restore',
        'latest',
        '--offline',
        '--fresh',
        '--yes',
        '--target',
        'nas',
    )
    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    marks = [
        next(i for i, c in enumerate(calls) if needle in c)
        for needle in (
            ' stop api jobs-worker backup-worker',
            ' up -d --wait postgres valkey',
            ' run --rm --no-deps db-migrate',
            'scripts.backup.restore --target nas --run latest --fresh',
        )
    ]
    assert marks == sorted(marks)
    assert calls[-1].endswith(' up -d')
    assert any('/ready' in line for line in shimmed.log_lines('curl'))
    assert 'the app runs on the restored library' in done.stdout + done.stderr


def _offline_restore(shimmed: Shimmed, inst: Path, **env: str) -> tuple[int, str]:
    _flags(shimmed, api=False)
    shimmed.flag('services', 'api\nbackup-worker\npostgres\nvalkey\n')
    done = cli(shimmed, inst, 'backup', 'restore', 'latest', '--offline', '--yes', **env)
    return done.returncode, done.stdout + done.stderr


@pytest.mark.parametrize('models', ['loading', 'missing', 'engine down'])
def test_a_restore_whose_app_does_not_get_ready_fails_and_says_the_library_is_restored(
    shimmed: Shimmed, inst: Path, models: str
) -> None:
    shimmed.flag('api_not_ready')
    state = {'loading': 'LOADING', 'missing': 'MISSING'}.get(models)
    if state:
        row = f'{{"name":"a","state":"{state}","reason":""}}'
        shimmed.flag('ready_503_body', f'{{"services":{{"models":{{"not_ready":[{row}]}}}}}}')
    code, said = _offline_restore(shimmed, inst, OP_READY_TIMEOUT='1')
    assert code == 1, said  # 2 is "refused, nothing was restored"
    assert 'restored restore point latest' in said
    assert 'the app is not ready; the library is restored' in said
    assert './openprocessor start' in said
    assert 'the app runs' not in said
    assert 'only partly restored' not in said


def test_a_restore_whose_services_do_not_start_fails_and_says_the_library_is_restored(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('up_all_fail')
    code, said = _offline_restore(shimmed, inst)
    assert code == 1, said
    assert 'the services did not start; the library is restored' in said
    assert './openprocessor start' in said
    assert 'the app runs' not in said


def test_a_failed_offline_restore_leaves_the_stack_stopped_and_says_what_next(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed, api=False)
    shimmed.flag('restore_script_fail')
    shimmed.flag('services', 'api\nbackup-worker\npostgres\nvalkey\n')
    done = cli(shimmed, inst, 'backup', 'restore', 'latest', '--offline', '--yes')
    assert done.returncode != 0
    said = done.stderr + done.stdout
    assert 'stays stopped' in said
    assert 'backup maintenance status' in said
    assert 'run the same command again' in said
    assert 'bringing the stack back up' not in said
    assert not _calls(shimmed)[-1].endswith(' up -d')


def test_a_failed_offline_restore_says_the_apps_stay_stopped_and_postgres_keeps_running(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed, api=False)
    shimmed.flag('restore_script_fail')
    shimmed.flag('services', 'api\nbackup-worker\npostgres\nvalkey\n')
    done = cli(shimmed, inst, 'backup', 'restore', 'latest', '--offline', '--yes')
    said = done.stderr + done.stdout
    assert 'only partly restored' in said
    assert 'postgres and valkey keep running' in said


def test_a_restore_refused_before_any_change_says_nothing_changed(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed, api=False)
    shimmed.flag('restore_script_fail', '2')
    shimmed.flag('services', 'api\nbackup-worker\npostgres\nvalkey\n')
    done = cli(shimmed, inst, 'backup', 'restore', 'deadbeef', '--offline', '--yes')
    assert done.returncode == 1
    said = done.stderr + done.stdout
    assert 'nothing was changed' in said
    assert 'as it was' in said
    assert './openprocessor start' in said
    assert 'postgres and valkey keep running' in said
    assert 'partly restored' not in said
    assert 'stays stopped' not in said
    assert not _calls(shimmed)[-1].endswith(' up -d')


def test_offline_restore_is_refused_while_the_api_answers(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    done = cli(shimmed, inst, 'backup', 'restore', 'latest', '--offline', '--yes')
    assert done.returncode == 2
    assert './openprocessor stop' in done.stderr + done.stdout
    assert not (shimmed.state / 'mutations.log').exists()


def test_the_stopped_service_list_gains_the_backup_worker() -> None:
    text = (REPO_ROOT / 'scripts' / 'lib' / 'cli_backup.sh').read_text()
    assert 'curation-assist-loop-worker backup-worker' in text


# ---- the old commands -------------------------------------------------------------------------


def test_db_backup_answers_unknown_command_with_the_new_name(shimmed: Shimmed, inst: Path) -> None:
    done = cli(shimmed, inst, 'db', 'backup')
    assert done.returncode != 0
    text = done.stderr + done.stdout
    assert 'Unknown command' in text
    assert 'backup now' in text
    assert not _calls(shimmed)


def test_the_help_names_backup_and_not_db() -> None:
    text = (REPO_ROOT / 'scripts' / 'lib' / 'cli_core.sh').read_text()
    assert 'backup restore <point|latest>' in text
    assert 'db backup' not in text


def test_the_backup_lib_ships_in_the_release() -> None:
    manifest = (REPO_ROOT / 'release-manifest.txt').read_text().split()
    assert 'scripts/lib/cli_backup.sh' in manifest
    assert 'scripts/lib/cli_db.sh' not in manifest


def test_direct_backs_up_through_the_services_while_the_api_answers_without_a_key(
    shimmed: Shimmed, inst: Path
) -> None:
    """The installer has no API key: its pre-upgrade backup is the server's own tool, `--direct`."""
    _flags(shimmed)
    done = cli(shimmed, inst, 'backup', 'now', '--direct', '--target', 'local')
    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    assert any(f'{PY} now --direct --target local' in c for c in calls)
    assert not any('--api-key' in c or 'OP_API_KEY' in c for c in calls)
    assert not any(' now --target local' in c and '--direct' not in c for c in calls)


def test_offline_and_direct_together_are_refused(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    done = cli(shimmed, inst, 'backup', 'now', '--offline', '--direct')
    assert done.returncode == 2
    assert not any('scripts.backup.cli' in c for c in _calls(shimmed))


# ---- target password (restoring onto a new install from an existing repository) ----------------


def _sheet(shimmed: Shimmed, text: str = 'old-install-pw-xyz') -> Path:
    path = shimmed.root / 'sheet' / 'repository_password'
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    return path


def test_target_password_installs_the_old_installs_password_and_keeps_the_new_one(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed)
    assert cli(shimmed, inst, 'backup', 'init').returncode == 0
    folder = inst / 'secrets' / 'backup' / 'local'
    new_own = (folder / 'repository_password').read_text()
    source = _sheet(shimmed)
    done = cli(shimmed, inst, 'backup', 'target', 'password', 'local', '--file', str(source))
    assert done.returncode == 0, done.stderr
    assert (folder / 'repository_password').read_text() == 'old-install-pw-xyz'
    assert stat.S_IMODE((folder / 'repository_password').stat().st_mode) == 0o600
    kept = [p for p in folder.iterdir() if p.name.startswith('repository_password.replaced-')]
    assert len(kept) == 1
    assert kept[0].read_text() == new_own
    assert stat.S_IMODE(kept[0].stat().st_mode) == 0o600
    assert 'old-install-pw-xyz' not in done.stdout + done.stderr + shimmed.log.read_text()


def test_target_password_refuses_what_is_not_a_password_file(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed)
    assert cli(shimmed, inst, 'backup', 'init').returncode == 0
    target = inst / 'secrets' / 'backup' / 'local' / 'repository_password'
    before = target.read_text()
    empty = shimmed.root / 'empty'
    empty.write_text('')
    for args in (
        ['local', '--file', str(shimmed.root / 'missing')],
        ['local', '--file', str(empty)],
        ['local', '--file', str(shimmed.root)],
        ['nosuch', '--file', str(_sheet(shimmed))],
        ['local'],
        ['local', '--file', str(target)],
    ):
        done = cli(shimmed, inst, 'backup', 'target', 'password', *args)
        assert done.returncode == 2, (args, done.stderr)
    assert target.read_text() == before


def test_the_recovery_sheet_starts_only_postgres_and_waits_a_bounded_time(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed, api=False)
    done = cli(shimmed, inst, 'backup', 'recovery-sheet')
    assert done.returncode == 0, done.stderr
    calls = _calls(shimmed)
    up = next(i for i, c in enumerate(calls) if ' up -d --wait --wait-timeout ' in c)
    assert calls[up].endswith(' postgres')
    run = next(i for i, c in enumerate(calls) if f'{PY_ONLINE} recovery-sheet' in c)
    assert up < run
    assert not any(f'{PY} recovery-sheet' in c for c in calls)


def test_the_recovery_sheet_is_given_the_hosts_backup_folder(shimmed: Shimmed, inst: Path) -> None:
    _flags(shimmed, api=False)
    assert cli(shimmed, inst, 'backup', 'recovery-sheet').returncode == 0
    run = next(c for c in _calls(shimmed) if f'{PY_ONLINE} recovery-sheet' in c)
    assert run.rstrip().endswith(f'recovery-sheet --host-dir {inst}/library-backup')


def test_the_recovery_sheet_follows_the_backup_dir_of_the_install(
    shimmed: Shimmed, inst: Path
) -> None:
    _flags(shimmed, api=False)
    env = inst / '.env'
    env.write_text(
        env.read_text() + 'OP_BACKUP_DIR=/srv/photos backup\nOP_BACKUP_NAS_DIR=/mnt/share\n'
    )
    assert cli(shimmed, inst, 'backup', 'recovery-sheet').returncode == 0
    run = next(c for c in _calls(shimmed) if f'{PY_ONLINE} recovery-sheet' in c)
    assert run.rstrip().endswith(
        'recovery-sheet --host-dir /srv/photos backup --nas-host-dir /mnt/share'
    )

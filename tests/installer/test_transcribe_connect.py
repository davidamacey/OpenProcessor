"""Connecting OpenTranscribe without editing .env: the installer's --transcribe-url / --transcribe-token-file
and `openprocessor transcribe connect|status`. The token is copied file to file (mode 600) and never printed."""

from __future__ import annotations

import stat
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry, env_file, env_only
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed
    from installer_snapshots import Restore

URL = 'http://ot.example.test:5174'
IN_CONTAINER = '/run/secrets/op_transcribe/token'
TOKEN = 'otk_TESTTOKEN0123456789abcdef'  # gitleaks:allow


def _token_file(tmp_path: Path, mode: int = 0o644) -> Path:
    path = tmp_path / 'ot.token'
    path.write_text(TOKEN + '\n')
    path.chmod(mode)
    return path


def _everything_printed(shimmed: Shimmed, inst: Path, *results) -> list[str]:
    texts = [(inst / '.env').read_text(), shimmed.log.read_text()]
    for r in results:
        texts += [r.stdout, r.stderr]
    log = inst / '.install' / 'install.log'
    if log.exists():
        texts.append(log.read_text())
    return texts


def test_installer_flags_write_both_keys_and_store_the_token(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    src = _token_file(tmp_path)
    result = configure(shimmed, '--transcribe-url', URL + '/', '--transcribe-token-file', str(src))
    assert result.returncode == 0, result.stderr
    inst = shimmed.root / 'inst'
    env = env_file(shimmed)
    assert env['OP_TRANSCRIBE_URL'] == URL
    assert env['OP_TRANSCRIBE_TOKEN_FILE'] == IN_CONTAINER
    stored = inst / 'secrets' / 'transcribe' / 'token'
    assert stored.read_text() == TOKEN + '\n'
    assert stat.S_IMODE(stored.stat().st_mode) == 0o600
    assert stat.S_IMODE(stored.parent.stat().st_mode) == 0o700
    for text in _everything_printed(shimmed, inst, result):
        assert TOKEN not in text


@pytest.mark.parametrize(
    'bad',
    [
        'ftp://ot.example.test',
        'ot.example.test',
        URL + '/api',
        'http://user:pw@ot.example.test:5174',
        URL + '?x=1',
        'http://',
    ],
)
def test_installer_refuses_a_bad_address(shimmed: Shimmed, bad: str) -> None:
    result = dry(shimmed, '--transcribe-url', bad)
    assert result.returncode == 2
    assert 'OpenTranscribe address' in result.stderr


def test_installer_refuses_an_empty_token_file(shimmed: Shimmed, tmp_path: Path) -> None:
    empty = tmp_path / 'empty'
    empty.write_text('')
    result = configure(shimmed, '--transcribe-url', URL, '--transcribe-token-file', str(empty))
    assert result.returncode == 2
    assert not (shimmed.root / 'inst' / 'secrets' / 'transcribe' / 'token').exists()


def test_a_rerun_without_the_flags_keeps_both_values(shimmed: Shimmed, tmp_path: Path) -> None:
    src = _token_file(tmp_path)
    first = configure(shimmed, '--transcribe-url', URL, '--transcribe-token-file', str(src))
    assert first.returncode == 0, first.stderr
    second = configure(shimmed)
    assert second.returncode == 0, second.stderr
    env = env_file(shimmed)
    assert env['OP_TRANSCRIBE_URL'] == URL
    assert env['OP_TRANSCRIBE_TOKEN_FILE'] == IN_CONTAINER
    assert (shimmed.root / 'inst' / 'secrets' / 'transcribe' / 'token').read_text() == TOKEN + '\n'


def test_cli_connect_then_status_never_shows_the_token(
    shimmed: Shimmed, restore: Restore, tmp_path: Path
) -> None:
    inst = restore('clean_lan', shimmed).resolve()
    src = _token_file(tmp_path)
    connected = cli(shimmed, inst, 'transcribe', 'connect', '--url', URL, '--token-file', str(src))
    assert connected.returncode == 0, connected.stderr
    env = env_file(shimmed)
    assert env['OP_TRANSCRIBE_URL'] == URL
    assert env['OP_TRANSCRIBE_TOKEN_FILE'] == IN_CONTAINER
    stored = inst / 'secrets' / 'transcribe' / 'token'
    assert stored.read_text() == TOKEN + '\n'
    assert stat.S_IMODE(stored.stat().st_mode) == 0o600
    status = cli(shimmed, inst, 'transcribe', 'status')
    assert status.returncode == 0, status.stderr
    assert URL in status.stdout
    assert 'present' in status.stdout
    for text in _everything_printed(shimmed, inst, connected, status):
        assert TOKEN not in text


def test_cli_connect_refuses_a_bad_address_and_writes_nothing(
    shimmed: Shimmed, restore: Restore
) -> None:
    inst = restore('clean_lan', shimmed).resolve()
    result = cli(shimmed, inst, 'transcribe', 'connect', '--url', URL + '/api')
    assert result.returncode == 2
    assert 'OP_TRANSCRIBE_URL' not in (inst / '.env').read_text().replace('# OP_TRANSCRIBE_URL', '')


def test_cli_connect_writes_the_computed_keys_to_managed_env_and_drops_an_old_env_line(
    shimmed: Shimmed, restore: Restore, tmp_path: Path
) -> None:
    """The two keys are not starter names: a stale line in .env would win over the new address."""
    inst = restore('clean_lan', shimmed).resolve()
    with (inst / '.env').open('a') as fh:
        fh.write('OP_TRANSCRIBE_URL=http://old.example.test:5174\n')
    src = _token_file(tmp_path)
    done = cli(shimmed, inst, 'transcribe', 'connect', '--url', URL, '--token-file', str(src))
    assert done.returncode == 0, done.stderr
    assert 'OP_TRANSCRIBE_URL' not in env_only(shimmed)
    assert 'OP_TRANSCRIBE_TOKEN_FILE' not in env_only(shimmed)
    managed = (inst / '.install' / 'managed.env').read_text()
    assert f'OP_TRANSCRIBE_URL={URL}\n' in managed
    assert f'OP_TRANSCRIBE_TOKEN_FILE={IN_CONTAINER}\n' in managed

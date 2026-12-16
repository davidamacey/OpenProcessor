"""``migrate_retired_env`` and ``refuse_retired_env`` for the two lists of plan 25 (``RETIRED_MOVED_ENV``,
``RETIRED_SECRET_ENV``): a moved setting's value goes to ``.install/settings-import.env`` and out of ``.env``, a secret's
value goes to its file under ``secrets/``, a commented line is left alone, nothing is ever printed but names, and the
secret list ships empty (the moved list is filled by the cards that move a setting). The lists are set in the test's own shell, after sourcing."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest


LIB = Path(__file__).resolve().parents[2] / 'scripts' / 'lib' / 'retired_env.sh'
MOVED = 'OP_TEST_MOVED|Settings > Server settings > Email'
SECRET = 'OP_TEST_SECRET|test/token|OP_TEST_SECRET_FILE'
VALUE = 'smtp.private-host.example'
TOKEN = 'plain-test-value-7'


def _bash(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', f'source {LIB}\n{script}', 'bash', *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env={'PATH': os.environ['PATH']},
    )


def _migrate(env: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    script = (
        f'RETIRED_MOVED_ENV=("{MOVED}")\nRETIRED_SECRET_ENV=("{SECRET}")\nmigrate_retired_env "$@"'
    )
    return _bash(script, str(env), *flags)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _env(tmp_path: Path, text: str) -> Path:
    env = tmp_path / '.env'
    env.write_text(text)
    return env


def test_a_current_env_without_a_retired_name_is_not_touched(tmp_path: Path) -> None:
    env = _env(tmp_path, 'OP_TEST_MOVED=x\nKEEP=1\n')
    done = _bash(
        'migrate_retired_env "$1"; echo "${#RETIRED_SECRET_ENV[@]}"',
        str(env),
    )
    assert done.stdout.strip() == '0'
    assert env.read_text() == 'OP_TEST_MOVED=x\nKEEP=1\n'
    assert not (tmp_path / '.install').exists()
    assert not (tmp_path / '.env.pre-0.8.0').exists()


def test_a_moved_value_goes_to_the_import_file_and_out_of_env(tmp_path: Path) -> None:
    env = _env(tmp_path, f'KEEP=1\nOP_TEST_MOVED={VALUE}\n# OP_TEST_MOVED=commented\nOTHER=2\n')
    done = _migrate(env)
    assert done.returncode == 0, done.stderr
    imported = tmp_path / '.install' / 'settings-import.env'
    assert imported.read_text() == f'OP_TEST_MOVED={VALUE}\n'
    assert _mode(imported) == 0o600
    assert env.read_text() == 'KEEP=1\n# OP_TEST_MOVED=commented\nOTHER=2\n'
    assert VALUE not in done.stdout + done.stderr
    assert 'OP_TEST_MOVED now lives in Settings > Server settings > Email' in done.stderr
    kept = tmp_path / '.env.pre-0.8.0'
    assert VALUE in kept.read_text()
    assert _mode(kept) == 0o600


def test_a_commented_line_alone_starts_nothing(tmp_path: Path) -> None:
    env = _env(tmp_path, '# OP_TEST_MOVED=x\n#OP_TEST_SECRET=y\n')
    assert _migrate(env).returncode == 0
    assert env.read_text() == '# OP_TEST_MOVED=x\n#OP_TEST_SECRET=y\n'
    assert not (tmp_path / '.install').exists()
    assert not (tmp_path / '.env.pre-0.8.0').exists()


def test_a_secret_goes_to_its_file_with_its_quotes_removed_and_is_never_printed(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path, f'OP_TEST_SECRET="{TOKEN}"\nKEEP=1\n')
    done = _migrate(env)
    assert done.returncode == 0, done.stderr
    secret = tmp_path / 'secrets' / 'test' / 'token'
    assert secret.read_text() == TOKEN
    assert _mode(secret) == 0o600
    assert env.read_text() == 'KEEP=1\n'
    assert TOKEN not in done.stdout + done.stderr
    assert 'secrets/test/token' in done.stderr


def test_a_secret_file_that_holds_something_is_not_overwritten(tmp_path: Path) -> None:
    secret = tmp_path / 'secrets' / 'test' / 'token'
    secret.parent.mkdir(parents=True)
    secret.write_text(TOKEN)
    env = _env(tmp_path, f'OP_TEST_SECRET={TOKEN}\n')
    assert _migrate(env).returncode == 0
    assert secret.read_text() == TOKEN
    assert env.read_text() == ''


@pytest.mark.parametrize(
    'raw',
    [
        'pa$$word',
        'pa${HOME}ss',
        r'back\slash',
        'token #comment',
        'token\t#comment',
        '"in"ner"',
        "it's",
        '"unterminated',
        ' padded ',
    ],
    ids=[
        'dollar',
        'interpolation',
        'backslash',
        'inline-comment',
        'tab-comment',
        'inner-dq',
        'inner-sq',
        'open-quote',
        'edge-space',
    ],
)
def test_a_secret_that_compose_would_read_differently_is_refused_by_name(
    tmp_path: Path, raw: str
) -> None:
    text = f'KEEP=1\nOP_TEST_SECRET={raw}\n'
    env = _env(tmp_path, text)
    done = _migrate(env)
    assert done.returncode != 0
    assert 'OP_TEST_SECRET' in done.stderr
    assert raw.strip() not in done.stdout + done.stderr
    assert env.read_text() == text, 'a refused upgrade leaves .env as it was'
    assert not (tmp_path / 'secrets' / 'test' / 'token').exists()


def test_a_secret_file_that_differs_from_the_env_value_is_refused_by_name(tmp_path: Path) -> None:
    secret = tmp_path / 'secrets' / 'test' / 'token'
    secret.parent.mkdir(parents=True)
    secret.write_text('already-there')
    text = f'OP_TEST_SECRET={TOKEN}\n'
    env = _env(tmp_path, text)
    done = _migrate(env)
    assert done.returncode != 0
    assert 'OP_TEST_SECRET' in done.stderr
    assert TOKEN not in done.stdout + done.stderr
    assert 'already-there' not in done.stdout + done.stderr
    assert env.read_text() == text
    assert secret.read_text() == 'already-there'


def test_running_it_twice_changes_nothing_the_second_time(tmp_path: Path) -> None:
    env = _env(tmp_path, f'OP_TEST_MOVED={VALUE}\nKEEP=1\n')
    _migrate(env)
    imported = tmp_path / '.install' / 'settings-import.env'
    before = (env.read_text(), imported.read_text())
    _migrate(env)
    assert (env.read_text(), imported.read_text()) == before


def test_a_rerun_with_a_corrected_value_replaces_the_value_already_imported(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path, f'OP_TEST_MOVED={VALUE}\nKEEP=1\n')
    _migrate(env)
    imported = tmp_path / '.install' / 'settings-import.env'
    imported.write_text(imported.read_text() + 'OP_OTHER=kept\n')
    env.write_text('OP_TEST_MOVED=corrected\nKEEP=1\n')
    assert _migrate(env).returncode == 0
    assert imported.read_text() == 'OP_OTHER=kept\nOP_TEST_MOVED=corrected\n'
    assert _mode(imported) == 0o600


def test_a_dry_run_changes_nothing(tmp_path: Path) -> None:
    text = f'OP_TEST_MOVED={VALUE}\nOP_TEST_SECRET={TOKEN}\n'
    env = _env(tmp_path, text)
    done = _migrate(env, '--dry-run')
    assert done.returncode == 0
    assert env.read_text() == text
    assert not (tmp_path / '.install').exists()
    assert not (tmp_path / 'secrets').exists()
    assert VALUE not in done.stderr


def test_the_refusal_names_where_a_moved_setting_lives_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env(tmp_path, f'OP_TEST_MOVED={VALUE}\nOP_TEST_SECRET={TOKEN}\n')
    script = (
        f'RETIRED_MOVED_ENV=("{MOVED}")\nRETIRED_SECRET_ENV=("{SECRET}")\nrefuse_retired_env "$@"'
    )
    refused = _bash(script, str(env))
    assert refused.returncode == 2
    assert 'OP_TEST_MOVED now lives in Settings > Server settings > Email' in refused.stderr
    assert 'OP_TEST_SECRET is now a secret file' in refused.stderr
    assert VALUE not in refused.stderr
    assert TOKEN not in refused.stderr
    assert _bash(script, str(env), '--migratable-ok').returncode == 0
    clean = tmp_path / 'clean'
    clean.mkdir()
    assert _bash(script, str(_env(clean, 'KEEP=1\n'))).returncode == 0


PREFIXED = 'OP_TEST_PREFIX_|Region profiles > the profile deployment-default'


def _migrate_prefixed(env: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    script = f'RETIRED_MOVED_ENV_PREFIXES=("{PREFIXED}")\nmigrate_retired_env "$@"'
    return _bash(script, str(env), *flags)


def test_every_name_under_a_moved_prefix_goes_to_the_import_file(tmp_path: Path) -> None:
    env = _env(
        tmp_path,
        f'KEEP=1\nOP_TEST_PREFIX_TEXT_FORMAT={VALUE}\n# OP_TEST_PREFIX_NAME=commented\n'
        'OP_TEST_PREFIX_NAME=plates\nOP_TEST_PREFIXED=1\n',
    )
    done = _migrate_prefixed(env)
    assert done.returncode == 0, done.stderr
    imported = (tmp_path / '.install' / 'settings-import.env').read_text()
    assert sorted(imported.splitlines()) == [
        'OP_TEST_PREFIX_NAME=plates',
        f'OP_TEST_PREFIX_TEXT_FORMAT={VALUE}',
    ]
    assert env.read_text() == 'KEEP=1\n# OP_TEST_PREFIX_NAME=commented\nOP_TEST_PREFIXED=1\n'
    assert VALUE not in done.stdout + done.stderr
    assert 'OP_TEST_PREFIX_NAME now lives in Region profiles' in done.stderr


def test_a_name_under_a_moved_prefix_is_refused_until_the_upgrade(tmp_path: Path) -> None:
    env = _env(tmp_path, f'OP_TEST_PREFIX_TEXT_FORMAT={VALUE}\n')
    script = f'RETIRED_MOVED_ENV_PREFIXES=("{PREFIXED}")\nrefuse_retired_env "$@"'
    refused = _bash(script, str(env))
    assert refused.returncode == 2
    assert 'OP_TEST_PREFIX_TEXT_FORMAT now lives in Region profiles' in refused.stderr
    assert VALUE not in refused.stderr
    assert _bash(script, str(env), '--migratable-ok').returncode == 0

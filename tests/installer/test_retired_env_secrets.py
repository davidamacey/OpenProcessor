"""The four secrets that were environment values (``RETIRED_SECRET_ENV`` of ``scripts/lib/retired_env.sh``, plan 25
card E5): the upgrade moves each value into its file under ``secrets/`` (mode 600, never printed) and out of ``.env``,
and the app refuses the name afterwards. The lists are the real ones, not injected."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

from src.config.retired_env import RETIRED_ENV


LIB = Path(__file__).resolve().parents[2] / 'scripts' / 'lib' / 'retired_env.sh'
# NAME, its file under secrets/, a value
SECRETS = (
    ('HF_TOKEN', 'huggingface/token', 'hf_x1y2z3'),
    ('GF_SECURITY_ADMIN_PASSWORD', 'grafana/admin_password', 'grafana-pw-77'),
    ('OP_TRANSCRIBE_PASSWORD', 'transcribe/password', 'transcribe-pw-88'),
    ('OP_VLM_API_KEY', 'vlm/env_endpoint', 'sk-vlm-key-99'),
)


def _bash(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', f'source {LIB}\n{script}', 'bash', *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env={'PATH': os.environ['PATH']},
    )


@pytest.mark.parametrize(('name', 'rel', 'value'), SECRETS)
def test_an_env_value_becomes_its_secret_file_and_leaves_env_without_a_trace(
    tmp_path: Path, name: str, rel: str, value: str
) -> None:
    env = tmp_path / '.env'
    env.write_text(f'KEEP=1\n{name}={value}\nOTHER=2\n')
    done = _bash('migrate_retired_env "$1"', str(env))
    assert done.returncode == 0, done.stderr
    secret = tmp_path / 'secrets' / rel
    assert secret.read_text() == value
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600
    assert env.read_text() == 'KEEP=1\nOTHER=2\n'
    assert value not in done.stdout + done.stderr
    assert name in done.stderr  # names only


@pytest.mark.parametrize(('name', 'rel', 'value'), SECRETS)
def test_a_name_left_in_env_is_refused_by_name_and_the_value_is_not_echoed(
    tmp_path: Path, name: str, rel: str, value: str
) -> None:
    env = tmp_path / '.env'
    env.write_text(f'{name}={value}\n')
    refused = _bash('refuse_retired_env "$1"', str(env))
    assert refused.returncode == 2
    assert name in refused.stderr
    assert value not in refused.stdout + refused.stderr


def test_every_moved_secret_is_refused_by_the_app_too() -> None:
    for name, _rel, _value in SECRETS:
        assert RETIRED_ENV[name].startswith('removed:'), name


def test_the_lists_hold_the_four_secrets_and_the_same_names_the_app_refuses() -> None:
    listed = _bash('for e in "${RETIRED_SECRET_ENV[@]}"; do echo "$e"; done').stdout.splitlines()
    assert sorted(e.split('|')[0] for e in listed) == sorted(n for n, _r, _v in SECRETS)
    assert sorted(e.split('|')[1] for e in listed) == sorted(r for _n, r, _v in SECRETS)

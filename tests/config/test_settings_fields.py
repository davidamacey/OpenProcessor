"""Every field of ``Settings`` has a reader outside the class: a field nothing reads is env-settable and does
nothing, which a person sets and trusts (env-minimal plan, class D)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from src.config.settings import Settings


ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = 'src/config/settings.py'


def _readers(field: str) -> list[str]:
    """Files other than the class's own that spell ``.field`` (an attribute read of the settings)."""
    done = subprocess.run(
        ['rg', '-l', '--glob', '*.py', rf'\.{field}\b', 'src', 'scripts'],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        timeout=60,
    )
    return [line for line in done.stdout.splitlines() if line and line != SETTINGS_FILE]


def test_every_settings_field_is_read_somewhere() -> None:
    unread = sorted(name for name in Settings.model_fields if not _readers(name))
    assert not unread, f'Settings fields nothing reads (delete them): {unread}'


def test_the_served_version_is_not_an_env_setting(monkeypatch) -> None:
    monkeypatch.setenv('API_VERSION', '9.9.9')
    monkeypatch.setenv('OP_BUILD_VERSION', '1.2.3')
    assert 'api_version' not in Settings.model_fields
    assert Settings().api_version == '1.2.3'
    assert re.match(r'^\S+$', Settings().api_version)

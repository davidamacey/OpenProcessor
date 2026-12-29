"""Every field of ``Settings`` has a reader outside the class: a field nothing reads is env-settable and does
nothing, which a person sets and trusts (env-minimal plan, class D)."""

from __future__ import annotations

import re
from pathlib import Path

from src.config.settings import Settings


ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = 'src/config/settings.py'


def _attributes_read() -> set[str]:
    """Every ``.name`` spelled in the Python files other than the class's own."""
    found: set[str] = set()
    for top in ('src', 'scripts'):
        for path in (ROOT / top).rglob('*.py'):
            if path != ROOT / SETTINGS_FILE:
                found.update(re.findall(r'\.(\w+)', path.read_text(encoding='utf-8')))
    return found


def test_every_settings_field_is_read_somewhere() -> None:
    unread = sorted(set(Settings.model_fields) - _attributes_read())
    assert not unread, f'Settings fields nothing reads (delete them): {unread}'


def test_the_served_version_is_not_an_env_setting(monkeypatch) -> None:
    monkeypatch.setenv('API_VERSION', '9.9.9')
    monkeypatch.setenv('OP_BUILD_VERSION', '1.2.3')
    assert 'api_version' not in Settings.model_fields
    assert Settings().api_version == '1.2.3'
    assert re.match(r'^\S+$', Settings().api_version)

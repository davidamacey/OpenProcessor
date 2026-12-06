"""The deployment ceiling of text on an object: its default, the lower-of rule, and the startup refusal."""

from __future__ import annotations

import pytest

from src.config.env import EnvError
from src.config.identity_text import MODES, effective_mode, identity_text_ceiling, lower_mode


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_IDENTITY_TEXT_MAX_MODE', raising=False)


def test_the_ceiling_defaults_to_raw() -> None:
    assert identity_text_ceiling() == 'raw'


def test_a_blank_value_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', '  ')
    assert identity_text_ceiling() == 'raw'


@pytest.mark.parametrize('value', ['off', 'raw'])
def test_a_set_value_is_read_live(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', value)
    assert identity_text_ceiling() == value


@pytest.mark.parametrize('value', ['keyed', 'on', 'RAWW', '1'])
def test_a_malformed_value_refuses_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', value)
    with pytest.raises(EnvError, match='OP_IDENTITY_TEXT_MAX_MODE'):
        identity_text_ceiling()


def test_the_lower_of_two_modes_wins() -> None:
    assert lower_mode('raw', 'off') == 'off'
    assert lower_mode('off', 'raw') == 'off'
    assert lower_mode('raw', 'raw') == 'raw'
    assert lower_mode('off', 'off') == 'off'


@pytest.mark.parametrize(
    ('row', 'ceiling', 'expected'),
    [
        (None, 'raw', 'raw'),
        (None, 'off', 'off'),
        ('off', 'raw', 'off'),
        ('raw', 'raw', 'raw'),
        ('raw', 'off', 'off'),
    ],
)
def test_the_effective_mode_is_the_lower_of_the_row_and_the_ceiling(
    monkeypatch: pytest.MonkeyPatch, row: str | None, ceiling: str, expected: str
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', ceiling)
    assert effective_mode(row) == expected


def test_the_modes_are_the_ones_the_wire_and_the_table_offer() -> None:
    from src.db.models.library_advanced import IDENTITY_TEXT_MODES
    from src.schemas.curation.library_identity_text import MODES_OFFERED

    assert MODES == MODES_OFFERED == IDENTITY_TEXT_MODES


def test_startup_refuses_a_malformed_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.app import lifespan

    monkeypatch.setattr('src.config.retired_env.reject_retired_env', lambda: None)
    monkeypatch.setattr('src.clients.photo_path.require_front_settings', lambda: None)
    monkeypatch.setattr('src.config.faces.faces_enabled', lambda: True)
    monkeypatch.setattr(
        'src.services.detection.profile_registry.ensure_env_region_profile', lambda: None
    )
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'keyed')
    with pytest.raises(EnvError, match='OP_IDENTITY_TEXT_MAX_MODE'):
        lifespan._preflight()

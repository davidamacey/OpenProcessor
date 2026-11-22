"""The media settings: defaults, and a value the reader cannot use refuses naming the variable."""

from __future__ import annotations

import pytest

from src.config.env import EnvError
from src.config.media import MediaSettings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_MEDIA_TRANSCODE', raising=False)
    monkeypatch.delenv('OP_MEDIA_CACHE_MAX_GB', raising=False)


def test_the_defaults_offer_nvenc_and_a_50_gb_cache() -> None:
    settings = MediaSettings.from_env()
    assert (settings.transcode, settings.cache_max_gb) == ('nvenc', 50)


def test_values_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MEDIA_TRANSCODE', 'off')
    monkeypatch.setenv('OP_MEDIA_CACHE_MAX_GB', '200')
    settings = MediaSettings.from_env()
    assert (settings.transcode, settings.cache_max_gb) == ('off', 200)


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('OP_MEDIA_TRANSCODE', 'cpu'),
        ('OP_MEDIA_CACHE_MAX_GB', '0'),
        ('OP_MEDIA_CACHE_MAX_GB', '-5'),
        ('OP_MEDIA_CACHE_MAX_GB', 'lots'),
    ],
)
def test_a_bad_value_refuses_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(EnvError, match=name):
        MediaSettings.from_env()

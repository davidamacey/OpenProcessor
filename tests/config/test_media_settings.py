"""The media settings: the cache bound's default and refusals, and the transcode switch read from the server setting."""

from __future__ import annotations

import pytest

from src.config.env import EnvError
from src.config.media import MediaSettings, transcode_on
from src.schemas.curation.admin_settings import VideoSettings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_MEDIA_CACHE_MAX_GB', raising=False)


def test_the_default_is_a_50_gb_cache() -> None:
    assert MediaSettings.from_env().cache_max_gb == 50


def test_the_value_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MEDIA_CACHE_MAX_GB', '200')
    assert MediaSettings.from_env().cache_max_gb == 200


@pytest.mark.parametrize('value', ['0', '-5', 'lots'])
def test_a_bad_value_refuses_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv('OP_MEDIA_CACHE_MAX_GB', value)
    with pytest.raises(EnvError, match='OP_MEDIA_CACHE_MAX_GB'):
        MediaSettings.from_env()


def test_the_transcode_switch_follows_the_server_setting_never_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_MEDIA_TRANSCODE', 'off')
    assert transcode_on(VideoSettings()) is True
    assert transcode_on(VideoSettings(transcode='off')) is False

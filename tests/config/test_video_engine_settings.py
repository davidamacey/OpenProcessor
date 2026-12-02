"""The video engine settings: defaults, and a value the reader cannot use refuses by name."""

from __future__ import annotations

import pytest

from src.config.env import EnvError
from src.config.video_engine import DEFAULT_URLS, VideoEngineSettings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_VIDEO_ANALYSE', raising=False)
    monkeypatch.delenv('OP_VIDEO_ENGINE_URLS', raising=False)


def test_the_defaults_analyse_on_the_first_engine() -> None:
    settings = VideoEngineSettings.from_env()
    assert settings.analyse == 'on'
    assert settings.urls == ('video-engine-0:50051',) == DEFAULT_URLS


def test_both_engines_are_read_in_order_and_blanks_are_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_VIDEO_ENGINE_URLS', ' video-engine-0:50051, ,video-engine-1:50051 ')
    assert VideoEngineSettings.from_env().urls == ('video-engine-0:50051', 'video-engine-1:50051')


def test_off_needs_no_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'off')
    monkeypatch.setenv('OP_VIDEO_ENGINE_URLS', ',')
    settings = VideoEngineSettings.from_env()
    assert (settings.analyse, settings.urls) == ('off', ())


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('OP_VIDEO_ANALYSE', 'maybe'),
        ('OP_VIDEO_ENGINE_URLS', ','),
        ('OP_VIDEO_ENGINE_URLS', 'video-engine-0'),
        ('OP_VIDEO_ENGINE_URLS', 'http://video-engine-0:50051'),
        ('OP_VIDEO_ENGINE_URLS', 'video-engine-0:50051,video-engine-0:50051'),
    ],
)
def test_analysis_on_with_no_usable_engine_refuses_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(EnvError) as raised:
        VideoEngineSettings.from_env()
    assert raised.value.name == name

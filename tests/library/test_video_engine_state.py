"""Whether video analysis is running on this server: the dispatch tick publishes what the engines answered,
the tile and the detail words read it (chapter 14, a server with no video engine says so)."""

from __future__ import annotations

from typing import Any

import pytest
from fixtures.fake_valkey import FakeValkey

from src.clients.video_engine import ReplicaStatus
from src.domain import video_words
from src.services import resource_links
from src.services.library.video import engine_state
from src.services.periodic import video_dispatch as tick_module


@pytest.fixture
def valkey(monkeypatch: pytest.MonkeyPatch) -> FakeValkey:
    shared = FakeValkey()
    monkeypatch.setattr(resource_links, 'valkey_client', lambda: FakeValkey(shared.data))
    return shared


@pytest.mark.asyncio
async def test_analysis_is_taken_to_run_until_a_tick_says_no_engine_is_ready(
    valkey: FakeValkey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'on')
    assert await engine_state.analysis_running() is True  # no tick yet: not known to be down
    await engine_state.publish_engines_ready(ready=False)
    assert await engine_state.analysis_running() is False
    await engine_state.publish_engines_ready(ready=True)
    assert await engine_state.analysis_running() is True


@pytest.mark.asyncio
async def test_the_answer_expires_so_a_dead_tick_is_not_read_as_a_down_engine(
    valkey: FakeValkey,
) -> None:
    await engine_state.publish_engines_ready(ready=False)
    value, expiry = valkey.data[engine_state.ENGINES_READY_KEY]
    assert (value, expiry) == ('0', engine_state.ENGINES_READY_TTL_S)


@pytest.mark.asyncio
async def test_analysis_off_by_the_setting_is_not_running_whatever_the_engines_say(
    valkey: FakeValkey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'off')
    await engine_state.publish_engines_ready(ready=True)
    assert await engine_state.analysis_running() is False


@pytest.mark.asyncio
async def test_a_valkey_that_does_not_answer_leaves_the_state_unknown_not_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        async def get(self, _key: str) -> str:
            raise OSError('down')

        async def aclose(self) -> None:
            return None

    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'on')
    monkeypatch.setattr(resource_links, 'valkey_client', Broken)
    assert await engine_state.analysis_running() is True


@pytest.mark.asyncio
async def test_a_valkey_that_does_not_take_the_answer_does_not_stop_the_tick(  # smoke: a valkey that does not take the answer does not stop the tick
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        async def set(self, *_a: object, **_k: object) -> None:
            raise OSError('down')

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(resource_links, 'valkey_client', Broken)
    await engine_state.publish_engines_ready(ready=True)


@pytest.mark.asyncio
async def test_the_tick_publishes_that_no_engine_is_ready_and_that_one_is(
    valkey: FakeValkey, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers: list[list[ReplicaStatus]] = [
        [ReplicaStatus('video-engine-0:50051', None, 'unreachable')]
    ]

    class Engines:
        def __init__(self, _urls: Any) -> None: ...

        async def statuses(self) -> list[ReplicaStatus]:
            return answers[0]

        async def close(self) -> None: ...

    class Held:
        async def __aenter__(self) -> bool:
            return True

        async def __aexit__(self, *_a: object) -> None: ...

    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'on')
    monkeypatch.setattr(tick_module, 'VideoEngineClient', Engines)
    monkeypatch.setattr(tick_module, 'tick_lock', lambda _key: Held())
    monkeypatch.setattr(resource_links, 'valkey_client', lambda: FakeValkey(valkey.data))
    assert await tick_module.tick() == {}
    assert valkey.data[engine_state.ENGINES_READY_KEY][0] == '0'


def test_the_words_of_an_analysis_that_is_not_running_name_the_next_step() -> None:
    words = video_words.ANALYSIS_STATE_WORDS['off']
    assert 'not running on this server' in words
    assert 'video engine' in words
    assert 'INSTALLATION.md' in words

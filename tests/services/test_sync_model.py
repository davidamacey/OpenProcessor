"""The sync engine client of the worker-thread callers: one client per engine address, kept for the process."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.services import sync_model


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    sync_model._model_client.cache_clear()


def test_the_client_is_the_one_of_the_engines_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sync_model,
        'ModelClient',
        lambda url, make_room: SimpleNamespace(url=url, make_room=make_room),
    )
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'engine-a:8001')
    client = cast('Any', sync_model.engine_client())
    assert client.url == 'engine-a:8001'
    assert callable(client.make_room), 'a model this client loads can free the card'


def test_the_client_is_kept_for_the_process_per_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sync_model, 'ModelClient', lambda url, make_room: object())
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'engine-a:8001')
    first = sync_model.engine_client()
    assert sync_model.engine_client() is first
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'engine-b:8001')
    assert sync_model.engine_client() is not first

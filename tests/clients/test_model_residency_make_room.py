"""A load the card cannot hold: idle models are unloaded and the load is tried again.

The engine is the gRPC fake of ``tests/clients/_engine_server.py``; the policy
(``idle_unload.make_room``) is injected into the loaders as their callers inject it.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest
from clients._engine_server import CLIP_TEXT, PE_IMAGE, YOLO, Running

from src.clients import model_residency
from src.clients.engine_control import EngineControl, EngineControlError, SyncEngineControl
from src.clients.model_client_manager import ModelClientManager
from src.services.models import idle_unload as rules


if TYPE_CHECKING:
    from collections.abc import Collection

# ---------------------------------------------------------------- no make_room: as before


@pytest.mark.asyncio
async def test_a_load_that_fits_never_asks_for_room(engine: Running) -> None:
    async def no_room(wanted: str, keep: Collection[str]) -> list[str]:
        raise AssertionError('nothing was refused')

    assert await model_residency.ensure_loaded(YOLO, keep=[PE_IMAGE], make_room=no_room) is True
    assert await model_residency.load_unloaded([YOLO, CLIP_TEXT], make_room=no_room) == [CLIP_TEXT]


@pytest.mark.asyncio
async def test_make_room_chooses_nothing_by_default(engine: Running) -> None:
    assert await rules.make_room(EngineControl(), YOLO, (), (), now=time.time()) == []


def test_the_sync_control_reads_and_unloads_on_the_callers_client(engine: Running) -> None:
    engine.engine.states[YOLO] = 'READY'
    control = SyncEngineControl(ModelClientManager.get_sync_client(engine.url))

    rows = {r['name']: r['state'] for r in asyncio.run(control.index())}
    assert rows[YOLO] == 'READY'
    assert int(asyncio.run(control.statistics(YOLO))['model_stats'][0]['inference_count']) == 7
    asyncio.run(control.unload(YOLO))
    assert engine.engine.states[YOLO] == 'UNAVAILABLE'


def test_the_sync_control_names_the_engines_refusal(engine: Running) -> None:
    control = SyncEngineControl(ModelClientManager.get_sync_client(engine.url))
    with pytest.raises(EngineControlError, match='NOT_FOUND'):
        asyncio.run(control.unload('no_such_model'))

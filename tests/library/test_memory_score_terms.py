"""``GET {L}/memories/{memory_id}`` serves the named terms of the memory's score as the build stored them, and
``null`` for a memory built before the terms existed; the list cards carry none (database tier, pending the wave
run)."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest
from _exclusion_worlds import _sql
from _memories_world import bound, meanings_off
from _today_world import TERMS, seed_memory

from src.db.session import async_session_factory
from src.schemas.curation.library_create import MemoriesQuery, MemoryCard
from src.services.library.memories import detail


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _meanings_off(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)


async def read(world: dict[str, Any], wire_id: str) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], str(uuid.UUID(wire_id)))


async def test_the_terms_served_are_the_stored_ones(world: dict[str, Any]) -> None:
    terms = {**TERMS, 'people': 1.25, 'quality': 0.75}
    _key, wire_id = seed_memory(
        world, 'trip', dt.date(2020, 1, 1), dt.date(2020, 1, 3), world['keys'][:3], terms=terms
    )
    got = await read(world, wire_id)
    assert got.score_terms == terms


async def test_a_memory_built_before_the_terms_existed_serves_null(world: dict[str, Any]) -> None:
    key, wire_id = seed_memory(
        world, 'trip', dt.date(2020, 1, 1), dt.date(2020, 1, 3), world['keys'][:3]
    )
    _sql(world['pg'], 'UPDATE memory_details SET score_terms = NULL WHERE entity_key = %s', key)
    assert (await read(world, wire_id)).score_terms is None


async def test_the_list_cards_carry_no_terms(world: dict[str, Any]) -> None:
    seed_memory(world, 'trip', dt.date(2020, 1, 1), dt.date(2020, 1, 3), world['keys'][:3])
    async with bound(world), async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery())
    assert page.memories
    assert 'score_terms' not in MemoryCard.model_fields
    assert all('score_terms' not in card.model_dump() for card in page.memories)

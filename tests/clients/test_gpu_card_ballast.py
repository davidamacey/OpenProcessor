"""The memory the make-room GPU test holds on the card: its size on cards of 12, 24 and 48 GB, and that the test
fails when nothing was unloaded. The engine is a stand-in with the governor's own rule: a load is granted when the
card's free memory holds it beside the reserve."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.clients import engine_control
from src.clients.engine_control import EngineControlError
from src.services.models import server_status
from tests.gpu import card_ballast, test_gpu_make_room as gpu_test


if TYPE_CHECKING:
    from collections.abc import Iterator

MIB = 1024 * 1024
RESERVE = 1024 * MIB
TEXT = 1360 * MIB
IMAGE = 1097 * MIB


@pytest.mark.parametrize('free_mib', [7_000, 19_000, 43_000])
def test_the_second_model_is_refused_beside_the_first_and_fits_in_its_place(free_mib: int) -> None:
    free = free_mib * MIB
    held = card_ballast.ballast_bytes(free=free, reserve=RESERVE, first=TEXT, second=IMAGE)
    left = free - held
    assert left >= RESERVE
    assert left < IMAGE + RESERVE
    assert left + TEXT >= IMAGE + RESERVE


def test_a_card_that_is_full_already_needs_no_ballast() -> None:
    assert (
        card_ballast.ballast_bytes(free=RESERVE + 100, reserve=RESERVE, first=TEXT, second=IMAGE)
        == 0
    )


@pytest.mark.parametrize(('first', 'second'), [(0, IMAGE), (TEXT, 0), (400 * MIB, 900 * MIB)])
def test_sizes_that_prove_nothing_are_refused(first: int, second: int) -> None:
    with pytest.raises(ValueError, match='model'):
        card_ballast.ballast_bytes(free=9_000 * MIB, reserve=RESERVE, first=first, second=second)


class Card:
    """An engine, and the ballast of the test, on one card. ``leaks``: an unload gives no memory back."""

    def __init__(self, total_mib: int, *, leaks: bool = False) -> None:
        self.free = total_mib * MIB
        self.leaks = leaks
        self.loaded: dict[str, int] = {}
        self.clock = 0
        self.held = 0
        self.peak_held = 0
        self.sizes = dict.fromkeys(gpu_test.FILL_ORDER, 300 * MIB) | {
            gpu_test.FIRST: TEXT,
            gpu_test.SECOND: IMAGE,
        }

    async def index(self) -> list[dict[str, str]]:
        return [
            {
                'name': name,
                'version': '1',
                'state': 'READY' if name in self.loaded else 'UNAVAILABLE',
                'reason': '' if name in self.loaded else 'unloaded',
            }
            for name in self.sizes
        ]

    async def is_ready(self, name: str) -> bool:
        return name in self.loaded

    async def load(self, name: str) -> None:
        assert name not in self.loaded
        if self.sizes[name] + RESERVE > self.free:
            raise EngineControlError(f'load {name}', status='StatusCode.RESOURCE_EXHAUSTED')
        self.free -= self.sizes[name]
        self.clock += 1
        self.loaded[name] = self.clock

    async def unload(self, name: str) -> None:
        if self.loaded.pop(name, None) and not self.leaks:
            self.free += self.sizes[name]

    async def statistics(self, name: str) -> dict[str, Any]:
        return {'model_stats': [{'last_inference': self.loaded[name]}]}

    async def memory(self) -> server_status.EngineMemory:
        sizes = {name: self.sizes[name] for name in self.loaded}
        card = server_status.EngineCard('GPU-c', 'Card', '8.6', 0)
        return server_status.EngineMemory(sum(sizes.values()), sizes, card)

    def free_bytes(self) -> int:
        return self.free

    def hold(self, size: int) -> None:
        self.free -= size
        self.held += size
        self.peak_held = max(self.peak_held, self.held)

    @contextmanager
    def on_card(self, gpu_uuid: str) -> Iterator[Card]:
        assert gpu_uuid == 'GPU-c'
        try:
            yield self
        finally:
            self.free += self.held
            self.held = 0


def _run(card: Card, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_FRAME_ENGINE_VRAM_RESERVE_MIB', raising=False)
    monkeypatch.setattr(gpu_test, 'EngineControl', lambda: card)
    monkeypatch.setattr(engine_control, 'EngineControl', lambda: card)
    monkeypatch.setattr(server_status, 'read_engine_memory', card.memory)
    monkeypatch.setattr(card_ballast, 'on_card', card.on_card)
    monkeypatch.setattr(gpu_test, 'TICK_S', 0)
    asyncio.run(gpu_test._make_room_on_a_full_card())


@pytest.mark.parametrize('total_mib', [10_000, 22_000, 46_000])
def test_the_gpu_test_passes_on_a_card_that_holds_every_model(
    monkeypatch: pytest.MonkeyPatch, total_mib: int
) -> None:
    card = Card(total_mib)
    asyncio.run(card.load('plate_reader'))
    _run(card, monkeypatch)
    assert card.peak_held > 0
    assert card.held == 0
    assert set(card.loaded) == {'plate_reader'}
    assert card.free == (total_mib - 300) * MIB


def test_the_gpu_test_fails_when_no_model_is_unloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    async def nothing(*_args: object, **_kwargs: object) -> list[str]:
        return []

    monkeypatch.setattr(gpu_test.rules, 'make_room', nothing)
    card = Card(22_000)
    with pytest.raises(EngineControlError, match='unloaded: none; still short'):
        _run(card, monkeypatch)
    assert card.held == 0


def test_the_gpu_test_fails_when_an_unload_frees_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    card = Card(22_000, leaks=True)
    with pytest.raises(EngineControlError, match='still short'):
        _run(card, monkeypatch)
    assert card.held == 0

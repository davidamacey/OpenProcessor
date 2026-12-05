"""A memories build that is stopped goes on where it stopped (database tier, pending the wave run).

A build writes whole memories and finds the ones it made by their subject, so a run that was paused or
killed after the first memory leaves one memory, and the next run rebuilds that one (the same entity, no
copy) and makes the rest.
"""

from __future__ import annotations

from typing import Any

import pytest
from _memories_world import bound, build, days, meanings_off, memory_keys, small_profile


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

THREE = days((1, 3), (4, 6), (7, 8))


async def test_a_stopped_build_leaves_whole_memories_and_the_next_run_finishes_it(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch)
    small_profile(
        monkeypatch, moments=2
    )  # the three spans hold three, three and two of the world's photos
    asked = {'n': 0}

    def stop_after_the_first() -> bool:
        asked['n'] += 1
        return asked['n'] > 1

    async with bound(world):
        first = await build(world, 'period', THREE, cancelled=stop_after_the_first)
        stored = memory_keys(world)
        assert (first.created, first.rebuilt, len(stored)) == (1, 0, 1)

        second = await build(world, 'period', THREE)
        assert (second.created, second.rebuilt) == (2, 1)
        after = memory_keys(world)
        assert len(after) == 3
        assert stored[0] in after

        third = await build(world, 'period', THREE)
        assert (third.created, third.rebuilt) == (0, 3)
        assert memory_keys(world) == after


async def test_a_memory_is_matched_by_its_subject_not_by_its_photos(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)
    async with bound(world):
        await build(world, 'period', days((1, 3)))
        (key,) = memory_keys(world)
        again = await build(world, 'period', days((2, 4)))  # another first day: another subject
        assert (again.created, again.rebuilt) == (1, 0)
        assert key in memory_keys(world)
        assert len(memory_keys(world)) == 2

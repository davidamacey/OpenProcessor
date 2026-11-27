"""A person's edits of a memory survive a rebuild (database tier, pending the wave run).

A title, a save and a removed photo are claims over the generator's base: the rebuild (a refresh, for a
saved memory) keeps the entity,
rewrites its photos from the library as it is now, and never puts a removed photo back, not even as the
cover. Each edit is one library operation the library's undo takes back.
"""

from __future__ import annotations

from typing import Any

import pytest
from _memories_world import NOW, bound, build, meanings_off, producer_of, small_profile

from src.db.session import async_session_factory
from src.schemas.curation.library_create import (
    MemoriesQuery,
    Memory,
    MemoryPatch,
    MemoryPhotosRemoveRequest,
)
from src.services.library import operations
from src.services.library.memories import builder, detail, edits
from src.services.record.human import RevisionConflictError


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


async def _only_memory(world: dict[str, Any]) -> Memory:
    async with async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
    assert len(page.memories) == 1
    async with async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


def _photos(memory: Memory) -> list[str]:
    return [p.image_id for chapter in memory.chapters for p in chapter.photos]


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


async def test_a_title_a_save_and_a_removed_photo_survive_a_rebuild(world: dict[str, Any]) -> None:
    async with bound(world):
        made = await build(world, 'on_this_day')
        assert made.created == 1
        memory = await _only_memory(world)
        assert memory.state == 'suggested'
        assert memory.title_source == 'template'
        photos = _photos(memory)
        assert len(photos) == 7
        gone = photos[-1]

        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(title='Our June', state='saved', expected_revision=memory.revision),
        )
        await edits.remove_photos(
            world['project'], memory.memory_id, MemoryPhotosRemoveRequest(image_ids=[gone])
        )

        again = await build(world, 'on_this_day')
        assert (again.created, again.rebuilt) == (0, 0)  # the memory is saved: the build leaves it
        refreshed = await builder.refresh_one(
            world['project'],
            'on_this_day',
            producer_of('on_this_day'),
            f'on_this_day:{NOW.date().isoformat()}',
            loaded=None,
            now=NOW,
        )
        assert refreshed is True
        after = await _only_memory(world)

    assert after.memory_id == memory.memory_id
    assert (after.title, after.state) == ('Our June', 'saved')
    assert gone not in _photos(after)
    assert sorted(_photos(after)) == sorted(set(photos) - {gone})
    assert gone not in after.cover_url


async def test_a_stale_revision_is_refused_and_an_undo_brings_the_title_back(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await build(world, 'on_this_day')
        memory = await _only_memory(world)
        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(title='Our June', expected_revision=memory.revision),
        )
        with pytest.raises(RevisionConflictError):
            await edits.patch_memory(
                world['project'],
                memory.memory_id,
                MemoryPatch(title='Another', expected_revision=memory.revision),
            )
        renamed = await _only_memory(world)
        assert renamed.title == 'Our June'
        async with async_session_factory()() as session:
            listed = await operations.list_operations(
                session, world['project'], cursor=None, limit=10
            )
        newest = next(o for o in listed.operations if o.kind == 'memory_edit')
        assert newest.label == 'Edited a memory'
        await operations.undo_operation(world['project'], newest.op_id)
        assert (await _only_memory(world)).title == memory.title

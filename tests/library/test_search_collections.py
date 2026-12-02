"""The search names the collections whose words match (database tier, pending the wave run).

A note, a title and an album's description find their event, trip, memory or album; a dismissed memory, an
album whose photos a rule hides and a collection with no photo the person may see are left out; only the
first page of a typed query names collections.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from _exclusion_worlds import create_person_rule
from _memories_world import bound, build, meanings_off, small_profile
from _notes_world import event_of, events_of, patch_event

from src.db.session import async_session_factory
from src.schemas.curation.library_browse import AlbumCreate, AlbumPatch
from src.schemas.curation.library_create import MemoriesQuery, MemoryPatch
from src.schemas.curation.library_organise import LibrarySelection, TrashRequest
from src.schemas.curation.library_search import SearchQuery
from src.services.curation.list_cursor import encode_cursor
from src.services.library import album_members, albums, search
from src.services.library.memories import detail, edits


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)

    async def prepared(_s: Any, _p: Any, terms: Any, _encoder: Any) -> search._Prepared:
        """The words as typed and a space that needs no text tower: only the word list runs."""
        return search._Prepared(search._words_of(terms.q), cast('Any', object()), None, None)

    monkeypatch.setattr(search, '_prepare', prepared)


async def _search(world: dict[str, Any], words: str, cursor: str | None = None) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await search.search_library(
            session,
            world['project'],
            SearchQuery(q=words, cursor=cursor, limit=10),
            search.TextEncoder(lambda _space: None, None),
        )


async def _kinds(world: dict[str, Any], words: str) -> list[tuple[str, str | None]]:
    found = await _search(world, words)
    return [(c.kind, c.snippet) for c in found.collections]


async def _memory(world: dict[str, Any]) -> Any:
    await build(world, 'on_this_day')
    async with bound(world), async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


async def _album(world: dict[str, Any], title: str, photos: tuple[int, ...], text: str) -> str:
    made = await albums.create_album(world['project'], AlbumCreate(title=title))
    ids = [world['ids'][world['keys'][i]] for i in photos]
    await album_members.change_members(
        world['project'],
        made.album_id,
        'add',
        TrashRequest(selection=LibrarySelection(image_ids=ids)),
    )
    await albums.patch_album(
        world['project'],
        made.album_id,
        AlbumPatch(description=text, expected_revision=made.revision),
    )
    return made.album_id


async def test_the_words_of_a_note_find_an_event_with_the_matching_line(
    world: dict[str, Any],
) -> None:
    event_id = (await events_of(world))[0]
    assert await _kinds(world, 'harvest') == []
    seen = await event_of(world, event_id)
    await patch_event(
        world,
        event_id,
        note='We went to the Lisbon harvest festival',
        expected_revision=seen.revision,
    )
    found = await _search(world, 'harvest')
    (hit,) = found.collections
    assert (hit.kind, hit.kind_label, hit.collection_id) == ('event', 'Event', event_id)
    assert 'harvest' in (hit.snippet or '')
    assert hit.photo_count > 0
    assert hit.cover_url is not None
    assert hit.title


async def test_a_cleared_note_finds_nothing_and_an_accent_does_not_matter(
    world: dict[str, Any],
) -> None:
    event_id = (await events_of(world))[0]
    seen = await event_of(world, event_id)
    noted = await patch_event(
        world, event_id, note='Passeio em São Paulo', expected_revision=seen.revision
    )
    assert [k for k, _ in await _kinds(world, 'sao paulo')] == ['event']
    await patch_event(world, event_id, note=None, expected_revision=noted.revision)
    assert await _kinds(world, 'sao paulo') == []


async def test_a_title_finds_a_memory_and_a_dismissed_memory_is_left_out(
    world: dict[str, Any],
) -> None:
    memory = await _memory(world)
    async with bound(world):
        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(
                title='Summer beach days', state='saved', expected_revision=memory.revision
            ),
        )
    found = await _search(world, 'beach')
    (hit,) = found.collections
    assert (hit.kind, hit.collection_id, hit.snippet) == ('memory', memory.memory_id, None)
    assert hit.title == 'Summer beach days'
    async with bound(world), async_session_factory()() as session:
        now = await detail.get_memory(session, world['project'], memory.memory_id)
    async with bound(world):
        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(state='dismissed', expected_revision=now.revision),
        )
    assert await _kinds(world, 'beach') == []


async def test_an_album_description_finds_the_album_until_a_rule_hides_every_photo(
    world: dict[str, Any],
) -> None:
    album_id = await _album(world, 'River day', (0, 1), 'a picnic by the river')
    other = await _album(world, 'Garden', (4, 5), 'a picnic in the garden')
    found = await _search(world, 'picnic')
    assert {c.collection_id for c in found.collections} == {album_id, other}
    assert all(c.kind == 'album' and 'picnic' in (c.snippet or '') for c in found.collections)
    await create_person_rule(world, 'hide', 'ana')  # Ana is on the first two photos
    after = await _search(world, 'picnic')
    assert [c.collection_id for c in after.collections] == [other]


async def test_only_the_first_page_of_a_typed_query_names_collections(
    world: dict[str, Any],
) -> None:
    await _album(world, 'River day', (4, 5), 'a picnic by the river')
    assert len((await _search(world, 'picnic')).collections) == 1
    assert (
        await _search(world, 'picnic', cursor=encode_cursor('library_search', [3]))
    ).collections == []
    assert (await _search(world, 'p')).collections == []

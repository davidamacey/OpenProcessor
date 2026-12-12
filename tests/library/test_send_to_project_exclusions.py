"""Send to project leaves out the photos a block- or hide-level rule covers and counts them
(database tests, pending the wave run)."""

from __future__ import annotations

from typing import Any

import pytest
from _exclusion_worlds import PHOTOS, _sql, create_person_rule

from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_organise import LibrarySelection
from src.services.library import send_to_project as send


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(('level', 'left_out'), [('show_less', 0), ('block', 2), ('hide', 2)])
async def test_a_send_leaves_out_and_counts_the_photos_of_a_rule(
    world: dict[str, Any], level: str, left_out: int
) -> None:
    ids, keys = world['ids'], world['keys']
    await create_person_rule(world, level)
    every = LibrarySelection(image_ids=[ids[k] for k in keys])
    resolved = await send.resolve_photos_to_send(world['project'], every)
    assert resolved.n_left_out_by_rules == left_out
    assert len(resolved.keys) == PHOTOS - left_out
    assert (keys[0] in resolved.keys, keys[1] in resolved.keys) == (not left_out, not left_out)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(('level', 'left_out'), [('show_less', 0), ('block', 1), ('hide', 1)])
async def test_a_video_under_a_rule_is_left_out_of_the_send_like_a_photo(
    world: dict[str, Any], level: str, left_out: int
) -> None:
    """Two of the world's photos are videos (the rule covers the first); the send resolves them as videos, apart from
    the photos, and a rule leaves a video out the same way it leaves a photo out."""
    ids, keys = world['ids'], world['keys']
    videos = (keys[0], keys[2])
    _sql(
        world['pg'],
        "UPDATE photos SET media_kind = 'video' WHERE photo_key = ANY(%s)",
        list(videos),
    )
    _sql(
        world['pg'],
        "UPDATE photo_state SET media_kind = 'video' WHERE photo_key = ANY(%s)",
        list(videos),
    )
    await create_person_rule(world, level)
    every = LibrarySelection(image_ids=[ids[k] for k in keys])
    resolved = await send.resolve_photos_to_send(world['project'], every)
    assert resolved.video_keys == tuple(
        sorted(v for v in videos if not (left_out and v == keys[0]))
    )
    assert not set(videos) & set(resolved.keys)
    assert resolved.n_left_out_by_rules == (2 if left_out else 0)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_rule_enabled_after_the_request_is_applied_at_the_copy(
    world: dict[str, Any],
) -> None:
    """Audit L6: the keys resolved at the request are read again when their page is copied
    (``still_sendable``), so a block rule enabled in between takes its photos out."""
    project, ids, keys = world['project'], world['ids'], world['keys']
    every = LibrarySelection(image_ids=[ids[k] for k in keys])
    resolved = await send.resolve_photos_to_send(project, every)
    assert resolved.keys == tuple(keys)
    await create_person_rule(world, 'block')
    async with async_session_factory()() as session, project_tx(session, project):
        kept = await send.still_sendable(session, project, resolved.keys)
    assert kept == keys[2:]

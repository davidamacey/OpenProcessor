"""Send to project leaves out the photos a block- or hide-level rule covers and counts them
(database tests, pending the wave run)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from src.schemas.curation.library_organise import LibrarySelection
from src.services.library import send_to_project as send


sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_exclusion_surfaces as surfaces


world = surfaces.world
"""The surfaces' library: eight photos, Ana on the first two."""


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(('level', 'left_out'), [('show_less', 0), ('block', 2), ('hide', 2)])
async def test_a_send_leaves_out_and_counts_the_photos_of_a_rule(
    world: dict[str, Any], level: str, left_out: int
) -> None:
    ids, keys = world['ids'], world['keys']
    await surfaces.create_person_rule(world, level)
    every = LibrarySelection(image_ids=[ids[k] for k in keys])
    resolved = await send.resolve_photos_to_send(world['project'], every)
    assert resolved.n_left_out_by_rules == left_out
    assert len(resolved.keys) == surfaces.PHOTOS - left_out
    assert (keys[0] in resolved.keys, keys[1] in resolved.keys) == (not left_out, not left_out)

"""Take the place out of the titles of the stored memories, after the location policy was tightened.

The nightly build only rewrites the suggested memories whose candidate is still there, so every stored memory is
read here: a title the table made with a place becomes the same row without it, and a hosted model's title, which
cannot be read back, becomes the table's plain one. A calendar entry's own title is not from a photo's position. A
title a person typed is a claim over the generator's base title and stays; only the base and the chapter titles made
from it change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_writes as writes
from src.db.repos.entities import lock_entities
from src.db.repos.gallery_state import store_entity_states
from src.db.session import async_session_factory, project_tx
from src.domain.memory_titles import load_templates, plain_title, without_place
from src.services.library import settings as library_settings


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

PAGE = 500


def _title_without_place(stored: writes.MachineTitle, templates: Mapping[str, Any]) -> str | None:
    day = stored.period_start
    if stored.title_source == 'vlm':
        return plain_title(stored.kind, None, {}, day, templates)
    return without_place(stored.kind, stored.title, day, templates)


async def forget_places(project: uuid.UUID) -> int:
    """Retitle every stored memory whose machine title names a place, a page a transaction; how many were."""
    async with async_session_factory()() as session, project_tx(session, project):
        language = (await library_settings.read_values(session, project)).language
    templates = load_templates(language)
    changed, after = 0, 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            page = await writes.machine_titles(session, project, after, PAGE)
            wanted = {
                m.entity_key: (m.title, title)
                for m in page
                if (title := _title_without_place(m, templates)) is not None
            }
            if wanted:
                held = await lock_entities(session, sorted(wanted))
                await writes.rename_machines(session, {key: wanted[key][1] for key in held})
                await writes.retitle_chapters(session, {key: wanted[key] for key in held})
                await store_entity_states(session, project, held)
                changed += len(held)
        if len(page) < PAGE:
            return changed
        after = page[-1].entity_key

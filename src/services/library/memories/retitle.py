"""Take the place out of the stored memory titles, after the location policy was tightened.

The nightly build only rewrites the suggested memories whose candidate is still there, so every stored memory is
read here and its title rewritten as :func:`~src.services.library.memories.shown_titles.title_without_place` says.
A title a person typed is a claim over the generator's base title and stays; only the base and the chapter titles made
from it change. The title drafts are removed: a draft is free text from a phone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import library_memory_writes as writes, phone_hints as drafts
from src.db.repos.entities import lock_entities
from src.db.repos.gallery_state import store_entity_states
from src.db.session import async_session_factory, project_tx
from src.domain.memory_titles import load_templates
from src.services.library import settings as library_settings
from src.services.library.memories.shown_titles import title_without_place


if TYPE_CHECKING:
    import uuid

PAGE = 500


async def forget_places(project: uuid.UUID) -> int:
    """Retitle every stored memory whose machine title names a place, a page a transaction, and remove the title
    drafts; how many memories were retitled."""
    async with async_session_factory()() as session, project_tx(session, project):
        language = (await library_settings.read_values(session, project)).language
        await drafts.forget_drafts(session, project)
    templates = load_templates(language)
    changed, after = 0, 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            page = await writes.machine_titles(session, project, after, PAGE)
            wanted = {
                m.entity_key: (m.title, title)
                for m in page
                if (
                    title := title_without_place(
                        m.kind, m.title_source, m.period_start, m.title, templates
                    )
                )
                is not None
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

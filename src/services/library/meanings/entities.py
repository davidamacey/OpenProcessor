"""The entities of the meanings: one entity of kind ``meaning`` and one ``meaning_details`` row for each
meaning of the document.

A meaning the document no longer holds is not deleted: its details row goes ``active = false``, every
reader skips it, and the next batch of the build deletes its edges (an edit that brings the name back
reactivates the same entity, so a person's removals on it stay). The entity of a name never changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import meaning_reads as reads
from src.db.repos.gallery_state import create_machine_entities
from src.db.repos.meaning_writes import upsert_details
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    import uuid

    from src.services.library.meanings.document import LoadedSet


@dataclass(frozen=True)
class MeaningKeys:
    """The entity keys of a library's meanings."""

    by_name: dict[str, int]
    """Each meaning of the document, by name."""
    every: list[int]
    """Every meaning entity of the project, deactivated ones included (their edges are deleted)."""


async def sync(project: uuid.UUID, loaded: LoadedSet, analyser_id: int) -> MeaningKeys:
    """Create the entities the document has and the project lacks, and set every details row to the
    document at its revision. One transaction."""
    async with async_session_factory()() as session, project_tx(session, project):
        stored = await reads.meaning_entities(session, project)
        missing = [m for m in loaded.body.meanings if m.name not in stored]
        made = await create_machine_entities(
            session,
            project,
            'meaning',
            [(m.name, {'analyser_id': analyser_id}) for m in missing],
        )
        keys = {name: row.entity_key for name, row in stored.items()}
        keys.update({m.name: ref.entity_key for m, ref in zip(missing, made, strict=True)})
        held = {m.name for m in loaded.body.meanings}
        rows = [
            {
                'entity_key': keys[m.name],
                'meaning_kind': m.kind,
                'mode': m.mode,
                'active': True,
                'document_revision': loaded.revision,
            }
            for m in loaded.body.meanings
        ] + [
            {
                'entity_key': row.entity_key,
                'meaning_kind': row.meaning_kind,
                'mode': row.mode,
                'active': False,
                'document_revision': loaded.revision,
            }
            for name, row in stored.items()
            if name not in held
        ]
        await upsert_details(session, project, rows)
    return MeaningKeys({n: keys[n] for n in held}, sorted(keys.values()))


__all__ = ['MeaningKeys', 'sync']

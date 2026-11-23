"""A person's faces: the one definition that "forget this person" counts and erases.

A person's faces are the faces whose ``face_state`` names the person, or a person merged into it,
as ``assigned`` or ``confirmed``; a ``suggested`` face is a question, not the person's, and is
neither counted nor erased. Lane L-P2's forget route answers ``n_faces`` and ``n_photos`` in its
dry run and refuses a run whose ``confirm_count`` differs from ``n_faces`` at the job's start;
lane ER-a's person subject and L-P2's lists read the same functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import person_faces as repo
from src.domain.fold_face import chain_end


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class PersonFaces:
    face_keys: list[int]
    n_faces: int
    n_photos: int


async def person_chain(session: AsyncSession, project: uuid.UUID, person_key: int) -> list[int]:
    """The person and every person whose merge chain ends at it, ascending. Callers pass a live
    chain end (the persons L-P2 lists and forgets); a merged-away key gives only itself, so a
    forget can never reach the persons it was merged with."""
    merged = {
        p.entity_key: p.merged_into
        for p in await repo.persons(session, project)
        if p.merged_into is not None
    }
    return sorted({person_key} | {k for k in merged if chain_end(k, merged) == person_key})


async def faces_of_person(
    session: AsyncSession, project: uuid.UUID, person_key: int
) -> PersonFaces:
    """The person's faces (its chain's, exactly) and the number of distinct photos holding them."""
    rows = await repo.person_face_rows(
        session, project, await person_chain(session, project, person_key)
    )
    return PersonFaces(sorted(f for f, _ in rows), len(rows), len({p for _, p in rows}))

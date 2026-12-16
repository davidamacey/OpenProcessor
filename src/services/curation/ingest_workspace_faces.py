"""The faces a labeling project stores for its own filters (plan 17 section 3.6, card F7a).

A workspace that stored the stage ``face_traits`` has the engine find the faces of each new photo and judge their eyes
and smiles (the plan branches ``faces`` and ``expressions``, never ``face_embed``). This module reads that answer
(:func:`workspace_answer`, the same :class:`~src.services.curation.ingest_library.LibraryAnswer` a library's answer is,
made without vectors) and writes the face rows in the group's transaction (:func:`store_workspace_faces`): the
``faces`` table with its two score columns and its sharpness, beside the photo and nothing else. A workspace gets no
face vector, no person, no face state, no grouping row, no ledger row and no ``photo_face_traits`` row, so no job of the
people service can find these faces; the faces purge removes them with the library's (``erasure_purges``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos.analysers import face_detector_analyser
from src.db.repos.faces import delete_faces_of_photos
from src.db.repos.results import ResultWrite, upsert_results
from src.services.curation.ingest_library import (
    LibraryAnswer,
    LibraryPhoto,
    face_rows,
    library_answer,
)
from src.services.engine_faces import FACE_CONFIDENCE, face_spec


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients import frame_engine

#: The engine branches a workspace photo tolerates failing: the photo is still stored, with no face rows.
WORKSPACE_FACE_BRANCHES = frozenset({'faces', 'expressions'})


def workspace_answer(answer: frame_engine.EngineAnswer, width: int, height: int) -> LibraryAnswer:
    """The faces of an engine answer to a workspace plan: boxes, scores, quality, sharpness and the blink and smile
    scores of each face, and no vector."""
    return library_answer(
        answer,
        width,
        height,
        faces_on=True,
        text_on=False,
        signals_on=False,
        expressions_on=True,
        vectors=False,
    )


async def store_workspace_faces(
    session: AsyncSession,
    project: uuid.UUID,
    photos: Sequence[LibraryPhoto],
    *,
    refreshed: frozenset[int] = frozenset(),
) -> None:
    """Write the faces of ``photos`` (a workspace's, in the caller's transaction). A photo whose face branch failed or
    was not asked for has no row written: a missing answer is not "no faces". ``refreshed`` holds the keys of the
    photos that are an edit in place of a stored one: their old faces are replaced by the new answer (a face of a
    workspace has no person or claim to keep; an answer of "none" leaves none)."""
    answered = [p for p in photos if p.answer.faces is not None]
    if not answered:
        return
    await delete_faces_of_photos(
        session, project, [p.photo_key for p in answered if p.photo_key in refreshed]
    )
    analyser = await face_detector_analyser(session, face_spec(FACE_CONFIDENCE))
    rows: list[dict[str, Any]] = []
    for photo in answered:
        found, vectors = face_rows(photo, analyser)
        if vectors:  # the plan never asks for them: a vector here is a bug, not data to keep
            msg = 'a workspace photo carries face vectors'
            raise ValueError(msg)
        rows += found
    # the faces of a photo this ingest judged carry the two score columns, the others leave them out
    scored = [r for r in rows if 'eyes_closed' in r]
    unscored = [r for r in rows if 'eyes_closed' not in r]
    await upsert_results(
        session, project, [ResultWrite('faces', unscored), ResultWrite('faces', scored)]
    )

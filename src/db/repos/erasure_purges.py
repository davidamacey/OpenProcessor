"""The statements of the two purges that remove a whole kind of data from a project: every face with
its persons (``faces_all``) and every text line (``text_all``), plus the counts the face report reads.

Like :mod:`src.db.repos.erasure` every function takes the caller's session (a deployment-wide
transaction of the runner), acts in one project, and never commits. A chunk reads the first rows of
the project with no ``ORDER BY`` where the order is not needed: the rows it deletes leave the set,
so the next chunk reads the next ones, and an indexed project read stops after ``LIMIT`` rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.repos.erasure import PersonFace


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

# The first faces of the project in id order (uq_faces_face_id on project and face id), locked in that
# order (rank 7, FOR UPDATE OF the faces only), with what their delete and their crop files need. A
# purge reads no person state: every face goes, so each is read as one the person owns.
_LOCK_FIRST_FACES = text(
    """SELECT f.face_key, f.face_id, f.photo_key, p.image_id, f.bbox
FROM faces f JOIN photos p ON p.photo_key = f.photo_key
WHERE f.project_id = :p ORDER BY f.face_id LIMIT :n FOR UPDATE OF f"""
)
# The first person entities of the project (ix_entity_state_list on project and kind); the keys come
# back in key order so the entity locks that follow are taken in that order.
_PERSON_PAGE = text(
    """SELECT entity_key FROM entity_state WHERE project_id = :p AND kind = 'person'
ORDER BY entity_key LIMIT :n"""
)
# Delete the first lines of the project (ix_text_lines_project_id) and say which photos lost text.
_DELETE_TEXT_LINES = text(
    """DELETE FROM text_lines WHERE line_key IN (
  SELECT line_key FROM text_lines WHERE project_id = :p LIMIT :n)
RETURNING photo_key"""
)
# A photo that lost lines is no longer one whose text was read (the keep-out band of the meanings reads
# the row as "the whole text is on record"); the ledger's primary key (photo_key, kind).
_CLEAR_TEXT_READ = text(
    """DELETE FROM analysis_ledger
WHERE project_id = :p AND kind = 'text_reader' AND photo_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_FACE_COUNTS = text(
    """SELECT (SELECT count(*) FROM faces) AS faces,
  (SELECT count(*) FROM entity_state WHERE kind = 'person') AS persons,
  (SELECT count(*) FROM entity_state WHERE kind = 'person' AND name IS NOT NULL) AS named"""
)
_LINE_COUNT = text('SELECT count(*) FROM text_lines')
_FACE_PROJECTS = text(
    "SELECT DISTINCT project_id FROM faces UNION SELECT DISTINCT project_id FROM entity_state WHERE kind = 'person'"
)
_TEXT_PROJECTS = text('SELECT DISTINCT project_id FROM text_lines')


async def lock_first_faces(
    session: AsyncSession, project_id: uuid.UUID, limit: int
) -> list[PersonFace]:
    """Lock the first ``limit`` faces of the project and read them (empty when none is left)."""
    rows = await session.execute(_LOCK_FIRST_FACES, {'p': project_id, 'n': limit})
    return [
        PersonFace(r.face_key, r.face_id, r.photo_key, r.image_id, tuple(r.bbox), 'assigned')
        for r in rows
    ]


async def person_page(session: AsyncSession, project_id: uuid.UUID, limit: int) -> list[int]:
    """The keys of up to ``limit`` of the project's person entities, in key order."""
    rows = await session.execute(_PERSON_PAGE, {'p': project_id, 'n': limit})
    return [r.entity_key for r in rows]


async def delete_text_lines(session: AsyncSession, project_id: uuid.UUID, limit: int) -> list[int]:
    """Delete up to ``limit`` of the project's text lines; the photo key of each deleted line."""
    rows = await session.execute(_DELETE_TEXT_LINES, {'p': project_id, 'n': limit})
    return [r.photo_key for r in rows]


async def clear_text_read(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> None:
    """Drop the ``text_reader`` ledger row of each photo in ``photo_keys``: its text was erased."""
    keys = sorted(set(photo_keys))
    if keys:
        await session.execute(_CLEAR_TEXT_READ, {'p': project_id, 'keys': keys})


async def face_counts(session: AsyncSession) -> tuple[int, int, int]:
    """Faces, person entities and named person entities over every project the session sees."""
    row = (await session.execute(_FACE_COUNTS)).one()
    return int(row.faces), int(row.persons), int(row.named)


async def text_line_count(session: AsyncSession) -> int:
    return int((await session.execute(_LINE_COUNT)).scalar_one())


async def projects_with_faces(session: AsyncSession) -> list[uuid.UUID]:
    """The projects that still hold a face or a person entity."""
    return [r.project_id for r in await session.execute(_FACE_PROJECTS)]


async def projects_with_text(session: AsyncSession) -> list[uuid.UUID]:
    """The projects that still hold a text line."""
    return [r.project_id for r in await session.execute(_TEXT_PROJECTS)]

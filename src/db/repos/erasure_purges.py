"""The statements of the two purges that remove a whole kind of data from a project: every face with
its persons (``faces_all``) and every text line (``text_all``), plus the counts the face report reads.

Like :mod:`src.db.repos.erasure` every function takes the caller's session (a deployment-wide
transaction of the runner), acts in one project, and never commits. A chunk reads the first rows of
the project with no ``ORDER BY`` where the order is not needed: the rows it deletes leave the set,
so the next chunk reads the next ones, and an indexed project read stops after ``LIMIT`` rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.db.repos import phone_hints
from src.db.repos.erasure import PersonFace
from src.domain import job_states
from src.domain.phone_hint_kinds import FACE_KINDS, TEXT_KINDS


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
# Delete the first trait rows of the project (ix_photo_face_traits_project_id): the counts of a photo's blinks and smiles
# are made from the scores of its faces, so they go with the faces (plan 17 section 3.7).
_DELETE_FACE_TRAITS = text(
    """DELETE FROM photo_face_traits WHERE photo_key IN (
  SELECT photo_key FROM photo_face_traits WHERE project_id = :p LIMIT :n)
RETURNING photo_key"""
)
# The ledger rows that say those photos were judged, so a later switch-on finds them again (the ledger's primary key).
_FORGET_EXPRESSIONS = text(
    """DELETE FROM analysis_ledger WHERE project_id = :p AND kind = 'face_expressions' AND photo_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
# Delete the first lines of the project (ix_text_lines_project_id) and say which photos lost text.
_DELETE_TEXT_LINES = text(
    """DELETE FROM text_lines WHERE line_key IN (
  SELECT line_key FROM text_lines WHERE project_id = :p LIMIT :n)
RETURNING photo_key"""
)
# A photo that lost lines is no longer one whose text was read (the keep-out band of the meanings reads
# a ``done`` row as "the whole text is on record"). The row turns ``skipped`` rather than going: a missing
# row means "not read yet", where a rule's ``text_read`` window waits for ever. The ledger's primary key.
_CLEAR_TEXT_READ = text(
    """UPDATE analysis_ledger SET state = 'skipped', reason = 'text_erased', updated_at = now()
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
# A purge of every face of the library that has not ended (ix_jobs_project_recent: project, then kind).
_PURGE_RUNNING = text(
    "SELECT EXISTS (SELECT 1 FROM jobs WHERE project_id = :project AND kind = 'library_erasure' "
    "AND status = ANY(:active) AND params ->> 'subject' = 'faces_all')"
).bindparams(bindparam('active', type_=ARRAY(Text())))


async def faces_purge_running(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether a job that removes every face of the project is queued, running, paused or stopping."""
    found = await session.execute(
        _PURGE_RUNNING, {'project': project_id, 'active': sorted(job_states.ACTIVE)}
    )
    return bool(found.scalar_one())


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


async def delete_face_traits(session: AsyncSession, project_id: uuid.UUID, limit: int) -> list[int]:
    """Delete up to ``limit`` of the project's ``photo_face_traits`` rows; the photo key of each."""
    rows = await session.execute(_DELETE_FACE_TRAITS, {'p': project_id, 'n': limit})
    return [r.photo_key for r in rows]


async def forget_expressions_read(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> None:
    """Delete the ``face_expressions`` ledger rows of ``photo_keys``: the scores are gone, so the photos are not judged."""
    keys = sorted(set(photo_keys))
    if keys:
        await session.execute(_FORGET_EXPRESSIONS, {'p': project_id, 'keys': keys})


async def delete_text_lines(session: AsyncSession, project_id: uuid.UUID, limit: int) -> list[int]:
    """Delete up to ``limit`` of the project's text lines; the photo key of each deleted line."""
    rows = await session.execute(_DELETE_TEXT_LINES, {'p': project_id, 'n': limit})
    return [r.photo_key for r in rows]


async def clear_text_read(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> None:
    """Mark the ``text_reader`` row of each photo in ``photo_keys`` ``skipped`` (``text_erased``): its
    text was erased, so it no longer counts as read."""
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
    """The projects that still hold a face, a person entity or a phone's face quality hint."""
    held = {r.project_id for r in await session.execute(_FACE_PROJECTS)}
    return sorted(held | set(await phone_hints.projects_holding(session, FACE_KINDS)))


async def projects_with_text(session: AsyncSession) -> list[uuid.UUID]:
    """The projects that still hold a text line or a phone's text hint."""
    held = {r.project_id for r in await session.execute(_TEXT_PROJECTS)}
    return sorted(held | set(await phone_hints.projects_holding(session, TEXT_KINDS)))

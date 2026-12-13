"""The camera clocks and the photos of a camera body (plan 17 section 8).

Every function takes a session inside ``project_tx`` and never commits. A body is found by the digest of its key
(:mod:`src.domain.camera_clock`), the generated column ``camera_digest``, which ``ix_photo_capture_camera_digest`` holds
with the photo key; a statement compares the plain column because the key expression is not leakproof: the list of
bodies is a loose scan of that index (one probe per body, no read of the photos), a body's photos are counted from
the index alone and walked in key order with no sort, and no statement here reads a serial except to build the
name of a body. The clocks of a project are the rows of ``camera_clocks`` (``uq_camera_clocks_segment``, led by the
project, so the segments of a body are one range of it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, delete, insert, select, text

from src.config.advisory_locks import LIBRARY_CAMERA_CLOCKS
from src.db.models.camera_clocks import CameraClock
from src.domain import camera_clock as clock
from src.domain.camera_clock import Segment


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

BODY = f'project_id = :project AND ({clock.PRESENT_SQL}) AND {clock.DIGEST_COLUMN} = :digest'
"""The photos of one body: the project, a body at all (the partial index's predicate) and the digest of its key."""
_PRESENT = f'project_id = :project AND ({clock.PRESENT_SQL})'

# The bodies of a project after ``:after``, a page of them, by a loose scan of the digest index: each step is one
# probe for the next larger digest, then one probe for a photo of that digest to read the body's make and model.
_LOCK = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_CAMERA_CLOCKS}, hashtext(CAST(:project AS text)))'  # nosec B608  an int constant
)
_BODIES = text(
    'WITH RECURSIVE bodies AS ('
    f'(SELECT {clock.DIGEST_COLUMN} AS digest FROM photo_capture WHERE {_PRESENT} '
    f'AND {clock.DIGEST_COLUMN} > :after ORDER BY {clock.DIGEST_COLUMN} LIMIT 1) '
    'UNION ALL '
    f'SELECT (SELECT {clock.DIGEST_COLUMN} FROM photo_capture WHERE {_PRESENT} '
    f'AND {clock.DIGEST_COLUMN} > bodies.digest ORDER BY {clock.DIGEST_COLUMN} LIMIT 1) '
    'FROM bodies WHERE bodies.digest IS NOT NULL) '
    'SELECT b.digest, p.camera_serial, p.camera_make, p.camera_model FROM bodies b '
    'CROSS JOIN LATERAL (SELECT camera_serial, camera_make, camera_model FROM photo_capture '  # nosec B608  constant fragments; values are bound
    f'WHERE {_PRESENT} AND {clock.DIGEST_COLUMN} = b.digest LIMIT 1) p '
    'WHERE b.digest IS NOT NULL LIMIT :limit'
)
_ONE_PHOTO = text(
    f'SELECT camera_serial, camera_make, camera_model FROM photo_capture WHERE {BODY} LIMIT 1'  # nosec B608  constant fragments; values are bound
)
_COUNT = text(f'SELECT count(*) FROM photo_capture WHERE {BODY}')  # nosec B608  constant fragments; values are bound
_OWN_TIME = text(
    'SELECT count(*) FROM photo_capture c JOIN photo_state s ON s.photo_key = c.photo_key '
    f'WHERE c.project_id = :project AND ({clock.PRESENT_SQL}) '
    f"AND {clock.DIGEST_COLUMN} = :digest AND s.time_source = 'user'"  # nosec B608  constant fragments; values are bound
)
_CHUNK = text(
    f'SELECT photo_key FROM photo_capture WHERE {BODY} AND photo_key > :after ORDER BY photo_key LIMIT :n'  # nosec B608  constant fragments; values are bound
)
_PHOTO = text(
    'SELECT p.photo_key, c.camera_serial, c.camera_make, c.camera_model, c.taken_local AS raw_taken, '
    's.taken_local AS taken FROM photos p JOIN photo_capture c ON c.photo_key = p.photo_key '
    'JOIN photo_state s ON s.photo_key = p.photo_key '
    'WHERE p.project_id = :project AND p.image_id = :image_id AND NOT s.locked'
)


@dataclass(frozen=True)
class Body:
    """A body as the photos name it: the digest of its key and what its name is made of."""

    digest: str
    serial: str | None
    make: str | None
    model: str | None

    @property
    def key(self) -> str:
        key = clock.camera_key_of(self.serial, self.make, self.model)
        if key is None or clock.digest_of(key) != self.digest:
            msg = 'a body row that names no key'
            raise ValueError(msg)
        return key


@dataclass(frozen=True)
class PhotoTimes:
    """What the reference pair reads of one photo: its body, its time as the file said it and its time now."""

    photo_key: int
    serial: str | None
    make: str | None
    model: str | None
    raw_taken: dt.datetime | None
    taken: dt.datetime | None


async def lock_clocks(session: AsyncSession, project: uuid.UUID) -> None:
    """Hold the library's clock lock to the end of the transaction: two writers of one body's clock (or an edit and
    an undo) run one after the other, the second reading what the first committed."""
    await session.execute(_LOCK, {'project': project})


async def bodies_after(
    session: AsyncSession, project: uuid.UUID, after: str, limit: int
) -> list[Body]:
    """Up to ``limit`` bodies of the library whose digest is above ``after`` (``''`` for the first page), by digest."""
    rows = await session.execute(_BODIES, {'project': project, 'after': after, 'limit': limit})
    return [Body(r.digest, r.camera_serial, r.camera_make, r.camera_model) for r in rows]


async def body_of(session: AsyncSession, project: uuid.UUID, digest: str) -> Body | None:
    """The body with this digest, read from one of its photos; ``None`` when no photo of the library has it."""
    row = (await session.execute(_ONE_PHOTO, {'project': project, 'digest': digest})).first()
    return (
        None if row is None else Body(digest, row.camera_serial, row.camera_make, row.camera_model)
    )


async def photo_count(session: AsyncSession, project: uuid.UUID, digest: str) -> int:
    """The photos of a body, counted from the digest index alone."""
    return int((await session.execute(_COUNT, {'project': project, 'digest': digest})).scalar_one())


async def own_time_count(session: AsyncSession, project: uuid.UUID, digest: str) -> int:
    """The photos of a body whose time a person set for that photo: a camera clock never moves them."""
    return int(
        (await session.execute(_OWN_TIME, {'project': project, 'digest': digest})).scalar_one()
    )


async def photo_keys_after(
    session: AsyncSession, project: uuid.UUID, digest: str, after: int, n: int
) -> list[int]:
    """The next ``n`` photo keys of a body above ``after``, in key order (one range of the digest index)."""
    rows = await session.execute(
        _CHUNK, {'project': project, 'digest': digest, 'after': after, 'n': n}
    )
    return [int(k) for k in rows.scalars()]


async def photo_times(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID
) -> PhotoTimes | None:
    """The body and the times of one photo of the library that is not in the locked folder; ``None`` for no such photo."""
    row = (await session.execute(_PHOTO, {'project': project, 'image_id': image_id})).first()
    if row is None:
        return None
    return PhotoTimes(
        row.photo_key,
        row.camera_serial,
        row.camera_make,
        row.camera_model,
        row.raw_taken,
        row.taken,
    )


def _segment(row: Any) -> Segment:
    return Segment(row.raw_from, row.raw_to, row.offset_seconds)


async def clocks_of_library(session: AsyncSession, project: uuid.UUID) -> dict[str, list[Segment]]:
    """Every body's segments in order of their start, by key: what the fold reads once per call of the photo state
    writer (one range of ``uq_camera_clocks_segment``, which the project leads)."""
    rows = await session.execute(
        select(
            CameraClock.camera_key,
            CameraClock.raw_from,
            CameraClock.raw_to,
            CameraClock.offset_seconds,
        )
        .where(CameraClock.project_id == project)
        .order_by(CameraClock.camera_key, CameraClock.raw_from)
    )
    found: dict[str, list[Segment]] = {}
    for row in rows:
        found.setdefault(row.camera_key, []).append(_segment(row))
    return found


@dataclass(frozen=True)
class Clock:
    """A body's segments in order of their start and its revision."""

    segments: tuple[Segment, ...] = ()
    revision: int = 0


async def clocks_for_keys(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[str]
) -> dict[str, Clock]:
    """The clock of each of these bodies, by key (an empty clock for a body that has none). The revision is the newest
    segment's key: every change writes new rows, so an edit made against an older view names a number that is no
    longer current; ``0`` is a body with no clock."""
    segments: dict[str, list[Segment]] = {k: [] for k in keys}
    revision: dict[str, int] = dict.fromkeys(keys, 0)
    if keys:
        rows = await session.execute(
            select(
                CameraClock.camera_clock_key,
                CameraClock.camera_key,
                CameraClock.raw_from,
                CameraClock.raw_to,
                CameraClock.offset_seconds,
            )
            .where(CameraClock.project_id == project, CameraClock.camera_key.in_(list(keys)))
            .order_by(CameraClock.camera_key, CameraClock.raw_from)
        )
        for row in rows:
            segments[row.camera_key].append(_segment(row))
            revision[row.camera_key] = max(revision[row.camera_key], row.camera_clock_key)
    return {k: Clock(tuple(segments[k]), revision[k]) for k in keys}


_TIMES = text(
    'SELECT photo_key, taken_local FROM photo_state WHERE photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def taken_of(session: AsyncSession, keys: Sequence[int]) -> dict[int, dt.datetime | None]:
    """The effective capture time of each photo that has a ``photo_state`` row (its primary key)."""
    rows = await session.execute(_TIMES, {'keys': list(keys)})
    return {int(r.photo_key): r.taken_local for r in rows}


async def replace_segments(
    session: AsyncSession,
    project: uuid.UUID,
    key: str,
    segments: Sequence[Segment],
    *,
    created_by: str,
) -> None:
    """The body's segments become ``segments`` (none removes the clock): the old rows go and the new ones are
    written in the caller's transaction, which holds the library's clock lock."""
    await session.execute(
        delete(CameraClock).where(CameraClock.project_id == project, CameraClock.camera_key == key)
    )
    if segments:
        await session.execute(
            insert(CameraClock),
            [
                {
                    'project_id': project,
                    'camera_key': key,
                    'raw_from': s.raw_from,
                    'raw_to': s.raw_to,
                    'offset_seconds': s.offset_seconds,
                    'created_by': created_by,
                }
                for s in segments
            ],
        )

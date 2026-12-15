"""The burned copies of everything that leaves the account (``outbound_copies``; plan 15 section 4.10, Q14 to Q18).

Every function takes a session already inside ``project_tx`` and never commits. The statements are module constants
so the plan test (``tests/db/test_outbound_plans.py``) reads the very text the code sends.

* Q14, one copy by its key ``(project_id, photo_key, part, privacy_revision, styles, box_digest, recipe)``:
  :data:`INSERT_SQL` (``ON CONFLICT DO NOTHING``) then :data:`BY_KEY_SQL`, both through ``uq_outbound_copies_key``.
* Q17, the copy state of a page of share or zip items: :data:`STATES_SQL` (``photo_key = ANY`` in slices of :data:`CHUNK`
  through ``uq_outbound_copies_key``) and the one-statement batch :data:`INSERT_MANY_SQL` that makes the missing ones.
* Q17v, the video part of a zip's slice: the copies as Q17 (:data:`STATES_SQL` with ``part = 'video'``), the ledger rows of
  every video of the slice by the primary key (:data:`LEDGER_MANY_SQL`, the set form of Q18), the batch
  :data:`INSERT_MANY_VIDEO_SQL` that makes the missing ones with their ledger stamps, and the set forms of the touch and
  of the restart (:data:`TOUCH_MANY_SQL`, :data:`RESTART_MANY_SQL`, by the primary key ``copy_key``).
* The state changes and the ``used_at`` touch go through the primary key ``copy_key``.
* Q15, the copies of an older privacy revision, keyset ``(privacy_revision, copy_key)`` (written as a range on the leading column and the exact position, which row-level security lets serve as index conditions) through
  ``ix_outbound_copies_revision``; Q16, the copies not served for a while and the failed ones, keyset
  ``(used_at, copy_key)`` through ``ix_outbound_copies_used``. Both read the photo's wire id by its primary key.
* A video copy named by its wire id (the share file route's byte-range check): ``uq_outbound_copies_copy_id``.
* Q18, a video's ledger stamp: its ``analysis_ledger`` rows by the primary key ``(photo_key, kind)``, digested in
  Python (:func:`src.domain.video_burn.ledger_stamp`).

``used_at`` is when a copy was last asked for or served (at most once an hour while ready) and, for a copy that is
not ready, when its last attempt started: a failed copy is tried again, and swept, by that time.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger, Text

from src.db.queries.keyset import range_after
from src.db.rowcount import rows_affected
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

CHUNK: Final = 500
"""Rows per page of the sweep."""
TOUCH_EVERY: Final = dt.timedelta(hours=1)

_COLUMNS = (
    'copy_key, copy_id, photo_key, part, privacy_revision, styles, box_digest, recipe, state, reason, '
    'method, bytes, used_at, ledger_stamp, fallback'
)

INSERT_SQL = text(
    'INSERT INTO outbound_copies (project_id, photo_key, part, privacy_revision, styles, box_digest, recipe, '
    'ledger_stamp) VALUES (:project, :photo, :part, :revision, :styles, :digest, :recipe, :stamp) '
    'ON CONFLICT ON CONSTRAINT uq_outbound_copies_key DO NOTHING '
    f'RETURNING {_COLUMNS}'  # nosec B608  a fixed column list
)
BY_KEY_SQL = text(
    f'SELECT {_COLUMNS} FROM outbound_copies WHERE project_id = :project AND photo_key = :photo '  # nosec B608
    'AND part = :part AND privacy_revision = :revision AND styles = :styles AND box_digest = :digest '
    'AND recipe = :recipe'
)
TOUCH_SQL = text(
    'UPDATE outbound_copies SET used_at = now() WHERE copy_key = :copy AND project_id = :project '
    "AND state = 'ready' AND used_at < now() - make_interval(secs => :every_s)"
)
RESTART_SQL = text(
    "UPDATE outbound_copies SET state = 'pending', reason = NULL, method = NULL, bytes = NULL, job_id = NULL, "
    'used_at = now() WHERE copy_key = :copy AND project_id = :project '
    "AND state IN ('pending', 'failed') AND used_at < now() - make_interval(secs => :after_s) "
    'RETURNING extract(epoch FROM used_at)::bigint AS attempt'
)
READY_SQL = text(
    "UPDATE outbound_copies SET state = 'ready', method = :method, fallback = :fallback, bytes = :bytes, "
    'made_at = now(), '
    'used_at = now() WHERE copy_key = :copy AND project_id = :project '
    "AND state = 'pending' RETURNING copy_key"
)
FAILED_SQL = text(
    "UPDATE outbound_copies SET state = 'failed', reason = :reason WHERE copy_key = :copy "
    "AND project_id = :project AND state = 'pending' RETURNING copy_key"
)
BY_COPY_ID_SQL = text(
    f'SELECT {_COLUMNS} FROM outbound_copies WHERE project_id = :project AND copy_id = :copy_id'  # nosec B608
)
LEDGER_SQL = text(
    'SELECT kind, analyser_id, state, updated_at FROM analysis_ledger WHERE project_id = :project '
    'AND photo_key = :photo ORDER BY kind'
)
STATES_SQL = text(
    f'SELECT {_COLUMNS} FROM outbound_copies WHERE project_id = :project '  # nosec B608
    'AND photo_key = ANY(:keys) AND part = :part AND privacy_revision = :revision '
    'AND styles = :styles AND recipe = :recipe'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
INSERT_MANY_SQL = text(
    'INSERT INTO outbound_copies (project_id, photo_key, part, privacy_revision, styles, box_digest, recipe) '
    'SELECT CAST(:project AS uuid), w.photo_key, CAST(:part AS text), CAST(:revision AS integer), '
    'CAST(:styles AS text), w.box_digest, CAST(:recipe AS smallint) '
    'FROM unnest(:photos, :digests) AS w(photo_key, box_digest) '
    'ON CONFLICT ON CONSTRAINT uq_outbound_copies_key DO NOTHING '
    f'RETURNING {_COLUMNS}'  # nosec B608  a fixed column list
).bindparams(
    bindparam('photos', type_=ARRAY(BigInteger())), bindparam('digests', type_=ARRAY(Text()))
)
INSERT_MANY_VIDEO_SQL = text(
    'INSERT INTO outbound_copies (project_id, photo_key, part, privacy_revision, styles, box_digest, recipe, '
    'ledger_stamp) SELECT CAST(:project AS uuid), w.photo_key, CAST(:part AS text), CAST(:revision AS integer), '
    'CAST(:styles AS text), w.box_digest, CAST(:recipe AS smallint), w.ledger_stamp '
    'FROM unnest(:photos, :digests, :stamps) AS w(photo_key, box_digest, ledger_stamp) '
    'ON CONFLICT ON CONSTRAINT uq_outbound_copies_key DO NOTHING '
    f'RETURNING {_COLUMNS}'  # nosec B608  a fixed column list
).bindparams(
    bindparam('photos', type_=ARRAY(BigInteger())),
    bindparam('digests', type_=ARRAY(Text())),
    bindparam('stamps', type_=ARRAY(Text())),
)
LEDGER_MANY_SQL = text(
    'SELECT photo_key, kind, analyser_id, state, updated_at FROM analysis_ledger WHERE project_id = :project '
    'AND photo_key = ANY(:keys) ORDER BY photo_key, kind'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
TOUCH_MANY_SQL = text(
    'UPDATE outbound_copies SET used_at = now() WHERE copy_key = ANY(:copies) AND project_id = :project '
    "AND state = 'ready' AND used_at < now() - make_interval(secs => :every_s)"
).bindparams(bindparam('copies', type_=ARRAY(BigInteger())))
RESTART_MANY_SQL = text(
    "UPDATE outbound_copies SET state = 'pending', reason = NULL, method = NULL, bytes = NULL, job_id = NULL, "
    'used_at = now() WHERE copy_key = ANY(:copies) AND project_id = :project '
    "AND state IN ('pending', 'failed') AND used_at < now() - make_interval(secs => :after_s) "
    'RETURNING copy_key, extract(epoch FROM used_at)::bigint AS attempt'
).bindparams(bindparam('copies', type_=ARRAY(BigInteger())))
BY_COPY_KEYS_SQL = text(
    f'SELECT {_COLUMNS} FROM outbound_copies WHERE project_id = :project AND copy_key = ANY(:keys)'  # nosec B608
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
DELETE_SQL = text(
    'DELETE FROM outbound_copies WHERE project_id = :project AND copy_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
OLDER_REVISION_SQL = text(
    'SELECT c.copy_key, c.copy_id, c.privacy_revision AS cursor, p.image_id FROM outbound_copies c '  # nosec B608  constant fragments; every value is bound
    'JOIN photos p ON p.photo_key = c.photo_key WHERE c.project_id = :project '
    'AND c.privacy_revision < :current AND '
    + range_after([('c.privacy_revision', ':after_revision')], ('c.copy_key', ':after_key'))
    + ' ORDER BY c.privacy_revision, c.copy_key LIMIT :limit'
)
IDLE_SQL = text(
    'SELECT c.copy_key, c.copy_id, c.used_at AS cursor, p.image_id FROM outbound_copies c '  # nosec B608  constant fragments; every value is bound
    'JOIN photos p ON p.photo_key = c.photo_key WHERE c.project_id = :project '
    'AND c.used_at < :failed_before AND '
    + range_after([('c.used_at', ':after_used')], ('c.copy_key', ':after_key'))
    + " AND (c.state = 'failed' OR c.used_at < :unused_before) "
    'ORDER BY c.used_at, c.copy_key LIMIT :limit'
)

EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
"""The start of a Q16 walk."""


@dataclass(frozen=True)
class CopyRow:
    """One copy as stored."""

    copy_key: int
    copy_id: uuid.UUID
    photo_key: int
    part: str
    privacy_revision: int
    styles: str
    box_digest: str
    recipe: int
    state: str
    reason: str | None
    method: str | None
    bytes: int | None
    used_at: dt.datetime
    ledger_stamp: str | None = None
    """A video copy's digest of the video's analysis ledger rows when it was asked for (Q18)."""
    fallback: str | None = None


@dataclass(frozen=True)
class SweepRow:
    """A copy the sweep removes: its key, its folder's names and the cursor value of its page."""

    copy_key: int
    copy_id: uuid.UUID
    image_id: str
    cursor: Any


def _row(row: Mapping[Any, Any]) -> CopyRow:
    return CopyRow(
        row['copy_key'],
        row['copy_id'],
        row['photo_key'],
        row['part'],
        row['privacy_revision'],
        row['styles'],
        row['box_digest'],
        row['recipe'],
        row['state'],
        row['reason'],
        row['method'],
        row['bytes'],
        row['used_at'],
        row['ledger_stamp'],
        row['fallback'],
    )


async def get_or_create(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    photo_key: int,
    part: str,
    privacy_revision: int,
    styles: str,
    box_digest: str,
    recipe: int,
    ledger_stamp: str | None = None,
) -> tuple[CopyRow, bool]:
    """The copy of this key, and whether this call made its row (``pending``). Two callers of one key get one row:
    the loser of the insert reads the winner's."""
    key = {
        'project': project,
        'photo': photo_key,
        'part': part,
        'revision': privacy_revision,
        'styles': styles,
        'digest': box_digest,
        'recipe': recipe,
    }
    made = (
        (await session.execute(INSERT_SQL, {**key, 'stamp': ledger_stamp})).mappings().one_or_none()
    )
    if made is not None:
        return _row(made), True
    found = (await session.execute(BY_KEY_SQL, key)).mappings().one()
    return _row(found), False


async def copy_states(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    part: str,
    privacy_revision: int,
    styles: str,
    recipe: int,
) -> dict[tuple[int, str], CopyRow]:
    """Q17: the copies of a page of share or zip items for one ``part``, privacy revision, styles text and recipe, by
    ``(photo key, box digest)``. One statement per slice of :data:`CHUNK` keys through ``uq_outbound_copies_key``
    (``project_id``, then ``photo_key = ANY``); an older box revision of a photo is in the answer too, so the caller
    looks a photo up by the digest it computed now."""
    found: dict[tuple[int, str], CopyRow] = {}
    keys = sorted(set(photo_keys))
    for start in range(0, len(keys), CHUNK):
        rows = await session.execute(
            STATES_SQL,
            {
                'project': project,
                'keys': keys[start : start + CHUNK],
                'part': part,
                'revision': privacy_revision,
                'styles': styles,
                'recipe': recipe,
            },
        )
        for row in rows.mappings():
            copy = _row(row)
            found[(copy.photo_key, copy.box_digest)] = copy
    return found


async def create_missing(
    session: AsyncSession,
    project: uuid.UUID,
    wanted: Sequence[tuple[int, str]],
    *,
    part: str,
    privacy_revision: int,
    styles: str,
    recipe: int,
) -> list[CopyRow]:
    """The rows this call made ``pending`` for the ``(photo key, box digest)`` pairs ``wanted`` (a picture part: no
    ledger stamp), in one statement per slice of :data:`CHUNK`. A pair another caller made first is not in the answer:
    that caller started its job."""
    made: list[CopyRow] = []
    pairs = sorted(set(wanted))
    for start in range(0, len(pairs), CHUNK):
        chunk = pairs[start : start + CHUNK]
        rows = await session.execute(
            INSERT_MANY_SQL,
            {
                'project': project,
                'part': part,
                'revision': privacy_revision,
                'styles': styles,
                'recipe': recipe,
                'photos': [p for p, _d in chunk],
                'digests': [d for _p, d in chunk],
            },
        )
        made.extend(_row(r) for r in rows.mappings())
    return made


async def create_missing_videos(
    session: AsyncSession,
    project: uuid.UUID,
    wanted: Sequence[tuple[int, str, str]],
    *,
    privacy_revision: int,
    styles: str,
    recipe: int,
) -> list[CopyRow]:
    """The video copy rows this call made ``pending`` for the ``(photo key, box digest, ledger stamp)`` triples
    ``wanted``, one statement per slice of :data:`CHUNK`. A key another caller made first is not in the answer (that
    caller started its job)."""
    made: list[CopyRow] = []
    triples = sorted(set(wanted))
    for start in range(0, len(triples), CHUNK):
        chunk = triples[start : start + CHUNK]
        rows = await session.execute(
            INSERT_MANY_VIDEO_SQL,
            {
                'project': project,
                'part': 'video',
                'revision': privacy_revision,
                'styles': styles,
                'recipe': recipe,
                'photos': [p for p, _d, _s in chunk],
                'digests': [d for _p, d, _s in chunk],
                'stamps': [s for _p, _d, s in chunk],
            },
        )
        made.extend(_row(r) for r in rows.mappings())
    return made


async def touch_used_many(
    session: AsyncSession, project: uuid.UUID, copy_keys: Sequence[int]
) -> None:
    """:func:`touch_used` for every copy of ``copy_keys`` in one statement."""
    if copy_keys:
        await session.execute(
            TOUCH_MANY_SQL,
            {
                'copies': sorted(set(copy_keys)),
                'project': project,
                'every_s': TOUCH_EVERY.total_seconds(),
            },
        )


async def restart_many(
    session: AsyncSession, project: uuid.UUID, copy_keys: Sequence[int], *, after_s: float
) -> dict[int, int]:
    """:func:`restart` for every copy of ``copy_keys`` in one statement: the new attempt's stamp by copy key, for the
    copies this call put back to ``pending``."""
    if not copy_keys:
        return {}
    rows = await session.execute(
        RESTART_MANY_SQL,
        {'copies': sorted(set(copy_keys)), 'project': project, 'after_s': after_s},
    )
    return {int(r.copy_key): int(r.attempt) for r in rows}


async def touch_used(session: AsyncSession, project: uuid.UUID, copy_key: int) -> None:
    """Move ``used_at`` of a ready copy to now, when it is more than an hour old (one statement, no write otherwise)."""
    await session.execute(
        TOUCH_SQL,
        {'copy': copy_key, 'project': project, 'every_s': TOUCH_EVERY.total_seconds()},
    )


async def restart(
    session: AsyncSession, project: uuid.UUID, copy_key: int, *, after_s: float
) -> int | None:
    """Put a pending or failed copy whose last attempt started more than ``after_s`` seconds ago back to
    ``pending`` for a new attempt. One caller wins; the answer is the new attempt's stamp (seconds), else ``None``."""
    row = (
        await session.execute(
            RESTART_SQL, {'copy': copy_key, 'project': project, 'after_s': after_s}
        )
    ).one_or_none()
    return None if row is None else int(row.attempt)


async def mark_ready(
    session: AsyncSession,
    project: uuid.UUID,
    copy_key: int,
    *,
    method: str,
    size: int,
    fallback: str | None = None,
) -> bool:
    """End a pending copy ``ready`` (a video copy made whole also says why: ``fallback``); ``False`` when its row is
    gone or no longer pending."""
    row = await session.execute(
        READY_SQL,
        {
            'copy': copy_key,
            'project': project,
            'method': method,
            'fallback': fallback,
            'bytes': size,
        },
    )
    return row.one_or_none() is not None


async def by_copy_id(
    session: AsyncSession, project: uuid.UUID, copy_id: uuid.UUID
) -> CopyRow | None:
    """The copy of the wire id ``copy_id``, or ``None``."""
    found = await session.execute(BY_COPY_ID_SQL, {'project': project, 'copy_id': copy_id})
    row = found.mappings().one_or_none()
    return None if row is None else _row(row)


async def ledger_rows(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> list[tuple[str, int, str, dt.datetime]]:
    """Q18: the analysis ledger rows of one video, ``(kind, analyser id, state, updated at)`` by kind."""
    found = await session.execute(LEDGER_SQL, {'project': project, 'photo': photo_key})
    return [(r.kind, r.analyser_id, r.state, r.updated_at) for r in found]


async def ledger_rows_many(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, list[tuple[str, int, str, dt.datetime]]]:
    """Q18 for many videos in one statement: each video's ledger rows ``(kind, analyser id, state, updated at)``; a
    video with none has no entry."""
    found = await session.execute(
        LEDGER_MANY_SQL, {'project': project, 'keys': sorted(set(photo_keys))}
    )
    rows: dict[int, list[tuple[str, int, str, dt.datetime]]] = {}
    for r in found:
        rows.setdefault(r.photo_key, []).append((r.kind, r.analyser_id, r.state, r.updated_at))
    return rows


async def mark_failed(
    session: AsyncSession, project: uuid.UUID, copy_key: int, reason: str
) -> bool:
    """End a pending copy ``failed`` with a closed ``reason``; ``False`` when its row is gone."""
    row = await session.execute(
        FAILED_SQL, {'copy': copy_key, 'project': project, 'reason': reason}
    )
    return row.one_or_none() is not None


async def read_copies(
    session: AsyncSession, project: uuid.UUID, copy_keys: Sequence[int]
) -> list[CopyRow]:
    """The copies among ``copy_keys`` (one statement; a swept copy has no row)."""
    found = await session.execute(BY_COPY_KEYS_SQL, {'project': project, 'keys': list(copy_keys)})
    return [_row(r) for r in found.mappings()]


async def delete_copies(session: AsyncSession, project: uuid.UUID, copy_keys: Sequence[int]) -> int:
    """Delete the rows among ``copy_keys`` (their files are removed first by the caller)."""
    result = await session.execute(DELETE_SQL, {'project': project, 'keys': list(copy_keys)})
    return rows_affected(result)


def _sweep_rows(rows: Sequence[Mapping[Any, Any]]) -> list[SweepRow]:
    return [
        SweepRow(r['copy_key'], r['copy_id'], to_wire(r['image_id']), r['cursor']) for r in rows
    ]


async def older_revision_page(
    session: AsyncSession,
    project: uuid.UUID,
    current: int,
    *,
    after: tuple[int, int] = (0, 0),
) -> list[SweepRow]:
    """Q15: a page of copies of a privacy revision below ``current``, after the cursor ``(revision, copy key)``;
    each row's ``cursor`` is its revision."""
    found = await session.execute(
        OLDER_REVISION_SQL,
        {
            'project': project,
            'current': current,
            'after_revision': after[0],
            'after_key': after[1],
            'limit': CHUNK,
        },
    )
    return _sweep_rows(list(found.mappings()))


async def idle_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    unused_before: dt.datetime,
    failed_before: dt.datetime,
    after: tuple[dt.datetime, int] = (EPOCH, 0),
) -> list[SweepRow]:
    """Q16: a page of copies not served since ``unused_before`` and of failed ones last tried before
    ``failed_before``, after the cursor ``(used_at, copy key)``; each row's ``cursor`` is its ``used_at``."""
    found = await session.execute(
        IDLE_SQL,
        {
            'project': project,
            'unused_before': unused_before,
            'failed_before': failed_before,
            'after_used': after[0],
            'after_key': after[1],
            'limit': CHUNK,
        },
    )
    return _sweep_rows(list(found.mappings()))

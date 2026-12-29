"""The photos an analysis has never run on: no ledger row of its kind at all, though what it needs is there.

Photos stored before the ``classify`` stage, the ``expressions`` stage or the focus grid existed have no
``classifier``, ``face_expressions`` or ``focus_grid`` ledger row, so the selectors of the reprocess that read a
``pending`` or ``stage_off`` row (``pending_analysis``, ``rerun_reads.photos_stage_off``) never find them. These kinds
(:data:`~src.domain.staged_analysis.AbsentScope`) also count a photo with no row as waiting, once the analysis has
something to work on: the faces are stored (a ``face_detector`` row ``done``) or the sharpness was measured (a
``photo_signals`` row). The classifier needs nothing first: a photo with no item is marked done with no engine call,
so a row skipped for ``stage_off`` never stays behind.

Statements, with the index each uses (the plan test is ``tests/db/test_absent_analysis_plans.py``, run as the application
role): :func:`photos_absent` walks ``ix_photos_project_photo`` in photo order and probes the ledger's primary key
``(photo_key, kind)`` (and ``pk_photo_signals``) once per photo, with one statement per page; :func:`waiting_or_absent_among`
probes the same keys for the photos of one chunk. The statement text is built once per kind from fixed strings, never
from input.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.repos.rerun_reads import StoredPhoto
from src.domain.staged_analysis import STAGE_OFF_REASON
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import TextClause

#: What a photo needs before the analysis can run on it, per ledger kind: ``{a}`` is the photo table's alias.
BASIS: Final[dict[str, str]] = {
    'classifier': 'TRUE',
    'obb': 'TRUE',
    'face_expressions': (
        'EXISTS (SELECT 1 FROM analysis_ledger b WHERE b.photo_key = {a}.photo_key '
        "AND b.kind = 'face_detector' AND b.state = 'done')"
    ),
    'focus_grid': 'EXISTS (SELECT 1 FROM photo_signals b WHERE b.photo_key = {a}.photo_key)',
}


def _page(kind: str) -> TextClause:
    return text(
        'SELECT p.photo_key, p.image_id, p.storage_key FROM photos p '  # nosec B608
        "WHERE p.project_id = :project AND p.media_kind = 'photo' AND p.photo_key > :after "
        f'AND {BASIS[kind].format(a="p")} '
        'AND NOT EXISTS (SELECT 1 FROM analysis_ledger l WHERE l.photo_key = p.photo_key AND l.kind = :kind) '
        'ORDER BY p.photo_key LIMIT :n'
    )


def _among(kind: str) -> TextClause:
    return text(
        'SELECT k.photo_key FROM unnest(:keys) AS k(photo_key) '  # nosec B608
        f'WHERE {BASIS[kind].format(a="k")} '
        'AND NOT EXISTS (SELECT 1 FROM analysis_ledger l WHERE l.project_id = :project '
        'AND l.photo_key = k.photo_key AND l.kind = :kind '
        "AND NOT (l.state = 'pending' OR (l.state = 'skipped' AND l.reason = :stage_off))) "
        'ORDER BY k.photo_key'
    ).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


PAGES: Final[dict[str, TextClause]] = {kind: _page(kind) for kind in BASIS}
AMONG: Final[dict[str, TextClause]] = {kind: _among(kind) for kind in BASIS}


def counts_absent(kind: str) -> bool:
    """Whether a photo with no ledger row of ``kind`` waits for it."""
    return kind in BASIS


async def photos_absent(
    session: AsyncSession, project_id: uuid.UUID, kind: str, *, after: int, limit: int
) -> list[StoredPhoto]:
    """A keyset page of the photos the analysis ``kind`` has no ledger row for, that it can work on (see :data:`BASIS`)."""
    rows = await session.execute(
        PAGES[kind], {'project': project_id, 'kind': kind, 'after': after, 'n': limit}
    )
    return [StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key) for r in rows]


async def waiting_or_absent_among(
    session: AsyncSession, project_id: uuid.UUID, kind: str, photo_keys: Sequence[int]
) -> set[int]:
    """The photos among ``photo_keys`` the analysis ``kind`` can work on whose ledger row is absent, ``pending`` or
    ``skipped`` for ``stage_off``."""
    keys = sorted(set(photo_keys))
    if not keys:
        return set()
    rows = await session.execute(
        AMONG[kind],
        {'project': project_id, 'kind': kind, 'keys': keys, 'stage_off': STAGE_OFF_REASON},
    )
    return {r.photo_key for r in rows}

"""The photos whose ``faces``, ``text`` or ``signals`` analysis still waits: ledger rows ``pending``, or ``skipped``
for the reason ``stage_off`` (the project's processing choice left the stage out when the photo was stored).

A library on the ``tiny`` footprint ingests staged: the photo is stored with its detection and library vector, and its
``face_detector`` and ``text_reader`` ledger rows stay ``pending`` until the ``faces`` and ``ocr`` scopes of the
reprocess run them (``docs/design/deployment_profiles_plan.md`` section 6.3). Every statement filters by
``project_id`` and either looks rows up by their key or pages by ``photo_key``: no ``OFFSET``, no statement per photo.

Statements, with the index each uses (the plan test is ``tests/db/test_staged_analysis_plans.py``, run as the
application role):

* ``P1`` :data:`WAITING_AMONG` the keys of a chunk of photos whose row of one kind is ``pending`` or
  ``skipped``/``stage_off``: ``analysis_ledger_pkey`` (``photo_key``, ``kind``). A row skipped for any other reason
  (``faces_kept``, a photo the stage cannot read) is never waiting;
* ``P1b`` the same for the kinds that also wait with no row at all: :mod:`src.db.repos.absent_analysis`;
* ``P2`` :data:`HAS_PENDING` whether the project holds any such row: ``ix_analysis_ledger_open``;
* ``P3`` the next photos above a mark with a ``pending`` row is
  :func:`~src.db.repos.rerun_reads.photos_in_ledger_states` (``ix_analysis_ledger_open`` in photo order).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, String, bindparam, text

from src.db.repos.absent_analysis import counts_absent, waiting_or_absent_among
from src.domain.staged_analysis import STAGE_OFF_REASON


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

WAITING_AMONG = text(
    'SELECT photo_key FROM analysis_ledger WHERE project_id = :project AND kind = :kind '
    "AND (state = 'pending' OR (state = 'skipped' AND reason = :stage_off)) "
    'AND photo_key = ANY(:keys) ORDER BY photo_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
HAS_PENDING = text(
    "SELECT 1 FROM analysis_ledger WHERE project_id = :project AND kind = ANY(:kinds) AND state = 'pending' LIMIT 1"
).bindparams(bindparam('kinds', type_=ARRAY(String())))


async def waiting_among(
    session: AsyncSession, project_id: uuid.UUID, kind: str, photo_keys: Sequence[int]
) -> set[int]:
    """The photos among ``photo_keys`` whose ledger row of ``kind`` is ``pending`` or ``skipped`` for ``stage_off``; for
    a kind that also counts a photo with no row (:func:`~src.db.repos.absent_analysis.counts_absent`), the photos with
    none too, once the analysis can work on them."""
    if counts_absent(kind):
        return await waiting_or_absent_among(session, project_id, kind, photo_keys)
    keys = sorted(set(photo_keys))
    if not keys:
        return set()
    rows = await session.execute(
        WAITING_AMONG,
        {'project': project_id, 'kind': kind, 'keys': keys, 'stage_off': STAGE_OFF_REASON},
    )
    return {r.photo_key for r in rows}


async def has_pending(session: AsyncSession, project_id: uuid.UUID, kinds: Sequence[str]) -> bool:
    """Whether any photo of the project has a ``pending`` ledger row of one of ``kinds``."""
    row = await session.execute(HAS_PENDING, {'project': project_id, 'kinds': list(kinds)})
    return row.first() is not None


__all__ = ['HAS_PENDING', 'WAITING_AMONG', 'has_pending', 'waiting_among']

"""Analysers and the analysis ledger (15a section 2.3, R4).

An analyser row is immutable and shared by every project (``analysers`` has no project column): a new
prompt-pack revision or model build is a new row, and a configuration that returns to an earlier
state reuses the earlier row, so the re-run work list is an equality ("the photo's analyser is not
the project's current one, or its state is not ``done``"), never a "below" (15a m2).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.analysis import Analyser, AnalysisLedger
from src.db.repos.upserts import upsert_distinct
from src.domain.derived_keys import RENDITIONS
from src.domain.frame_engine_wire import PROTOCOL_VERSION


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.training_choice import DetectorRef


def config_sha256(params: Mapping[str, Any]) -> str:
    """The hash of an analyser's parameters: canonical JSON (sorted keys, no spaces), so the same
    configuration always names the same row."""
    canonical = json.dumps(params, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(canonical.encode('ascii')).hexdigest()


async def get_or_create_analyser(
    session: AsyncSession,
    *,
    kind: str,
    name: str,
    version: str,
    params: Mapping[str, Any],
    config_ref: Mapping[str, Any] | None = None,
) -> int:
    """The ``analyser_id`` of (kind, name, version, configuration), created when absent.

    ``ON CONFLICT DO NOTHING`` waits for a concurrent transaction that inserted the same identity
    to commit or abort, so the select that follows sees its row
    (https://www.postgresql.org/docs/18/sql-insert.html, "ON CONFLICT Clause"; READ COMMITTED takes
    a new snapshot per statement).
    """
    digest = config_sha256(params)
    values = {
        'kind': kind,
        'name': name,
        'version': version,
        'config_sha256': digest,
        'config_ref': dict(config_ref or {}),
    }
    inserted = await session.execute(
        pg_insert(Analyser)
        .values(values)
        .on_conflict_do_nothing(constraint='uq_analysers_identity')
        .returning(Analyser.analyser_id)
    )
    found = inserted.scalar_one_or_none()
    if found is not None:
        return int(found)
    return int(
        (
            await session.execute(
                select(Analyser.analyser_id).where(
                    Analyser.kind == kind,
                    Analyser.name == name,
                    Analyser.version == version,
                    Analyser.config_sha256 == digest,
                )
            )
        ).scalar_one()
    )


_DETECTOR_IDS = text(
    'SELECT a.analyser_id, a.name, a.version FROM analysers a '
    "WHERE a.kind = 'detector' AND (a.name, a.version) IN "
    '(SELECT n, v FROM unnest(CAST(:names AS text[]), CAST(:versions AS text[])) AS t(n, v))'
)


async def detector_analyser_ids(
    session: AsyncSession, refs: Sequence[DetectorRef]
) -> dict[str, tuple[int, ...]]:
    """The analyser ids of each detector in ``refs``, keyed by ``ref.id``, in one statement.

    A detector is a name and a version; every configuration row (``config_sha256``) of it answers,
    because an object of any of them carries that detector. A ref with no analyser is absent from
    the map. The probe reads ``uq_analysers_identity``."""
    if not refs:
        return {}
    wanted = {(ref.name, ref.version): ref.id for ref in refs}
    names, versions = zip(*wanted, strict=True)
    rows = await session.execute(_DETECTOR_IDS, {'names': list(names), 'versions': list(versions)})
    found: dict[str, list[int]] = {}
    for analyser_id, name, version in rows:
        found.setdefault(wanted[(name, version)], []).append(int(analyser_id))
    return {ref_id: tuple(sorted(ids)) for ref_id, ids in found.items()}


RENDITIONS_ANALYSER = 'frame_engine_renditions'


async def renditions_analyser(session: AsyncSession) -> int:
    """The analyser that names the engine's table of renditions (``photo_derivatives.analyser_id``).

    The engine states no renditions version of its own, so the version is its protocol version and
    the sizes and qualities of ``RENDITIONS`` are the parameters: a changed table is a new row."""
    return await get_or_create_analyser(
        session,
        kind='renditions',
        name=RENDITIONS_ANALYSER,
        version=str(PROTOCOL_VERSION),
        params={'renditions': [list(r) for r in RENDITIONS]},
    )


@dataclass(frozen=True)
class LedgerEntry:
    photo_key: int
    kind: str
    analyser_id: int
    state: str
    reason: str | None = None


async def record_ledger(
    session: AsyncSession, project_id: uuid.UUID, entries: Sequence[LedgerEntry]
) -> int:
    """Set what has been computed for each photo and analyser kind; an entry that says what the
    ledger already says writes nothing. ``updated_at`` moves only with another column."""
    return await upsert_distinct(
        session,
        AnalysisLedger,
        [
            {
                'photo_key': e.photo_key,
                'project_id': project_id,
                'kind': e.kind,
                'analyser_id': e.analyser_id,
                'state': e.state,
                'reason': e.reason,
            }
            for e in entries
        ],
        key=('photo_key', 'kind'),
        set_extra={'updated_at': func.now()},
    )


_WORK_LIST = text(
    """
    SELECT p.photo_key
    FROM photos p
    LEFT JOIN analysis_ledger l ON l.photo_key = p.photo_key AND l.kind = :kind
    WHERE p.project_id = :project AND p.photo_key > :after
      AND (l.photo_key IS NULL OR l.analyser_id <> :analyser OR l.state <> 'done')
    ORDER BY p.photo_key
    LIMIT :n
    """
)


async def photos_needing(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    kind: str,
    analyser_id: int,
    after_photo_key: int = 0,
    limit: int = 1000,
) -> list[int]:
    """The next page of the re-run work list of one analyser kind: photos with no ledger row, a row
    of another analyser, or a row that is not ``done``."""
    rows = await session.execute(
        _WORK_LIST,
        {
            'kind': kind,
            'project': project_id,
            'after': after_photo_key,
            'analyser': analyser_id,
            'n': limit,
        },
    )
    return [r.photo_key for r in rows]

"""The live duplicate verdicts of a project, read from the claim log (15a sections 2.2 and 3.3).

A verdict is a ``duplicate_verdict`` claim on a pair (``subject_crop_id``, ``subject_pair_id``, the two
wire ids in the order the act gave them) and its undo is a ``withdraw`` claim; there is no table of
its own. Every read here walks ``ix_claims_dup_verdict`` (``claims (project_id, claim_id DESC)`` where
the kind is ``duplicate_verdict``, migration ``0015``) newest first, and keeps a verdict only while no
withdraw names it (``uq_claims_withdraws``). The page is keyset on ``claim_id``, never ``OFFSET``.

Writing a verdict or its withdraw is :func:`src.db.repos.claims.append_claims`; the session is
inside ``project_tx`` and nothing here commits.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import BigInteger, Text, bindparam, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

NEWEST = 2**63 - 1  # the claim id a first page starts below

_LIVE = 'NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)'
_COLUMNS = 'c.claim_id, c.at, c.actor, c.subject_crop_id, c.subject_pair_id, c.payload'

_PAGE = text(
    f"""
    SELECT {_COLUMNS} FROM claims c
    WHERE c.project_id = :project AND c.kind = 'duplicate_verdict' AND c.claim_id < :before
      AND (CAST(:level AS text) IS NULL OR c.payload->>'level' = :level)
      AND (CAST(:member AS uuid) IS NULL
           OR c.subject_crop_id = :member OR c.subject_pair_id = :member)
      AND {_LIVE}
    ORDER BY c.claim_id DESC
    LIMIT :n
    """  # nosec B608  the column list and the liveness test are constants, values are bound
).bindparams(
    bindparam('project', type_=PG_UUID(as_uuid=True)),
    bindparam('before', type_=BigInteger()),
    bindparam('level', type_=Text()),
    bindparam('member', type_=PG_UUID(as_uuid=True)),
)

_BY_ID = text(
    f"""
    SELECT {_COLUMNS} FROM claims c
    WHERE c.project_id = :project AND c.kind = 'duplicate_verdict' AND c.payload->>'id' = :id
      AND {_LIVE}
    ORDER BY c.claim_id DESC
    LIMIT 1
    """  # nosec B608  the column list and the liveness test are constants, values are bound
).bindparams(bindparam('project', type_=PG_UUID(as_uuid=True)), bindparam('id', type_=Text()))

_OF_PAIR = text(
    f"""
    SELECT {_COLUMNS} FROM claims c
    WHERE c.project_id = :project AND c.kind = 'duplicate_verdict' AND c.payload->>'level' = :level
      AND c.subject_crop_id = :first AND c.subject_pair_id = :second
      AND {_LIVE}
    ORDER BY c.claim_id DESC
    """  # nosec B608  the column list and the liveness test are constants, values are bound
).bindparams(
    bindparam('project', type_=PG_UUID(as_uuid=True)),
    bindparam('level', type_=Text()),
    bindparam('first', type_=PG_UUID(as_uuid=True)),
    bindparam('second', type_=PG_UUID(as_uuid=True)),
)


@dataclass(frozen=True)
class VerdictRow:
    """One live verdict. ``level`` is the payload's (``image`` or ``crop``); ``first`` and
    ``second`` are wire ids; ``verdict_id`` is the wire id of the verdict itself."""

    claim_id: int
    verdict_id: uuid.UUID
    level: str
    first: str
    second: str
    decision: str
    actor: str
    at: dt.datetime


def _row(r: Any) -> VerdictRow:
    payload = r.payload
    return VerdictRow(
        claim_id=r.claim_id,
        verdict_id=uuid.UUID(payload['id']),
        level=payload['level'],
        first=to_wire(r.subject_crop_id),
        second=to_wire(r.subject_pair_id),
        decision=payload['decision'],
        actor=r.actor,
        at=r.at,
    )


async def page_verdicts(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    level: str | None = None,
    member: str | None = None,
    before: int = NEWEST,
    limit: int,
) -> list[VerdictRow]:
    """Live verdicts newest first, below claim id ``before`` (the last row of the page before);
    ``level`` keeps one payload level, ``member`` the verdicts that name one wire id."""
    rows = await session.execute(
        _PAGE,
        {
            'project': project_id,
            'before': before,
            'level': level,
            'member': None if member is None else uuid.UUID(member),
            'n': limit,
        },
    )
    return [_row(r) for r in rows]


async def find_verdict(
    session: AsyncSession, project_id: uuid.UUID, verdict_id: uuid.UUID
) -> VerdictRow | None:
    """The live verdict whose payload carries ``verdict_id``: what a ``DELETE`` withdraws."""
    rows = await session.execute(_BY_ID, {'project': project_id, 'id': str(verdict_id)})
    return next((_row(r) for r in rows), None)


async def verdicts_of_pair(
    session: AsyncSession, project_id: uuid.UUID, *, level: str, first: str, second: str
) -> list[VerdictRow]:
    """The live verdicts on one ordered pair at one payload level: what a new verdict replaces."""
    rows = await session.execute(
        _OF_PAIR,
        {
            'project': project_id,
            'level': level,
            'first': uuid.UUID(first),
            'second': uuid.UUID(second),
        },
    )
    return [_row(r) for r in rows]

"""The SQL of the review of an exclusion rule: the candidate photos waiting for a person, the faces
that make them candidates, the audit rows of the sweeps, and the person rules the nightly check reads.

Every function takes a session inside ``project_tx`` and never commits; every read is by set and names
its index (the plans are checked by ``tests/db/test_exclusion_sweep_plans.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.queries.keyset import SortKey, keyset_clause, sort_spec
from src.db.queries.totals import scalar_in_budget
from src.domain.list_totals import COUNT_BUDGET_MS, TOTAL_CAP, Total
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
CANDIDATE_SORT = sort_spec(
    'exclusion_candidates',
    [SortKey('c.score', 'real', 'desc')],
    tiebreak='c.candidate_key',
    tiebreak_kind='bigint',
)
"""Best score first, then the candidate's key: the order of ``ix_exclusion_candidates_review``."""
SWEEP_DONE, SWEEP_FAILED = 'done', 'failed'

# A photo is listed once, by its best candidate row: no other row of the rule and photo beats it. The
# photo is waiting (no decision under the rule, ``photo_exclusions`` primary key) and not in the trash
# (``photo_state`` primary key). The rows are read in the order of ix_exclusion_candidates_review.
_WAITING = (
    'FROM exclusion_candidates c WHERE c.rule_key = :rule AND c.project_id = :p '
    'AND NOT EXISTS (SELECT 1 FROM photo_exclusions d WHERE d.photo_key = c.photo_key '
    'AND d.rule_key = c.rule_key) '
    'AND EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = c.photo_key '
    'AND s.trashed_at IS NULL) '
    'AND NOT EXISTS (SELECT 1 FROM exclusion_candidates o WHERE o.rule_key = c.rule_key '
    'AND o.photo_key = c.photo_key AND (o.score > c.score '
    'OR (o.score = c.score AND o.candidate_key < c.candidate_key)))'
)

# The candidate rows of some photos (the unique index of exclusion_candidates, led by rule_key and
# photo_key), with the wire id of the face (primary key of faces) when the row names one.
_ROWS_OF_PHOTOS = text(
    'SELECT c.photo_key, c.face_key, f.face_id, c.evidence, c.score, c.candidate_key '
    'FROM exclusion_candidates c LEFT JOIN faces f ON f.face_key = c.face_key '
    'WHERE c.rule_key = :rule AND c.photo_key = ANY(:photos) '
    'ORDER BY c.photo_key, c.score DESC, c.candidate_key'
).bindparams(bindparam('photos', type_=_KEYS))

# The newest audit row of each rule: one index entry per rule (ix_exclusion_audit_rule), not the whole
# history of the rule that DISTINCT ON would read.
_LAST_AUDIT = text(
    'SELECT r.rule_key, a.run_at, a.sweep_state FROM unnest(CAST(:rules AS bigint[])) AS r(rule_key) '
    'CROSS JOIN LATERAL (SELECT x.run_at, x.sweep_state FROM exclusion_audit x '
    'WHERE x.rule_key = r.rule_key ORDER BY x.run_at DESC, x.audit_key DESC LIMIT 1) a'
).bindparams(bindparam('rules', type_=_KEYS))

# The enabled person rules of the library (at most 200 rules: the project's foreign-key index).
_PERSON_RULES = text(
    "SELECT rule_key, rule_id, (subject ->> 'entity_key')::bigint AS person FROM exclusion_rules "
    "WHERE project_id = :p AND subject_kind = 'person' AND enabled ORDER BY rule_key"
)

# One rule by its wire id (uq_exclusion_rules_rule_id, led by project_id).
_RULE_REF = text(
    'SELECT rule_key, subject_kind, rule_id FROM exclusion_rules '
    'WHERE project_id = :p AND rule_id = :rule_id'
)

# One rule by its wire id, when it is a person rule (uq_exclusion_rules_rule_id, led by project_id).
_PERSON_RULE = text(
    "SELECT rule_key, rule_id, (subject ->> 'entity_key')::bigint AS person FROM exclusion_rules "
    "WHERE project_id = :p AND rule_id = :rule_id AND subject_kind = 'person'"
)

_INSERT_AUDIT = text(
    'INSERT INTO exclusion_audit (project_id, rule_key, n_photos_excluded, n_candidates, n_reviewed, '
    'n_pending_faces, thresholds, face_model, sweep_state) SELECT :p, :rule, :excluded, :candidates, '
    ':reviewed, :pending, CAST(:thresholds AS jsonb), :face_model, :state '
    'WHERE EXISTS (SELECT 1 FROM exclusion_rules WHERE rule_key = :rule AND project_id = :p) '
    'RETURNING audit_key'
)


@dataclass(frozen=True)
class CandidateRow:
    photo_key: int
    face_key: int | None
    face_id: str | None
    evidence: str
    score: float


@dataclass(frozen=True)
class PersonRule:
    rule_key: int
    rule_id: uuid.UUID
    person_key: int


@dataclass(frozen=True)
class RuleRef:
    rule_key: int
    subject_kind: str
    rule_id: uuid.UUID


@dataclass(frozen=True)
class AuditCounts:
    n_photos_excluded: int
    n_candidates: int
    n_reviewed: int
    n_pending_faces: int


def _page_statement(keyset_sql: str) -> Any:
    return text(
        f'SELECT c.photo_key, {CANDIDATE_SORT.select_list()} {_WAITING}'  # nosec B608  constant fragments; values are bound
        f'{keyset_sql} ORDER BY c.score DESC, c.candidate_key LIMIT :limit'
    )


async def waiting_page(
    session: AsyncSession,
    project: uuid.UUID,
    rule_key: int,
    *,
    after: Sequence[Any] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """Up to ``limit`` waiting photos of the rule, best candidate first (one row per photo)."""
    clause = keyset_clause(CANDIDATE_SORT, after)
    rows = await session.execute(
        _page_statement(f' AND {clause.sql}' if clause.sql else ''),
        {'p': project, 'rule': rule_key, 'limit': limit, **clause.params},
    )
    return [dict(r._mapping) for r in rows]


async def waiting_total(session: AsyncSession, project: uuid.UUID, rule_key: int) -> Total:
    """The photos waiting for a decision, counted to the cap inside the budget."""
    statement = text(f'SELECT count(*) FROM (SELECT 1 {_WAITING} LIMIT :cap) n')  # nosec B608  constant fragments; values are bound
    counted = await scalar_in_budget(
        session,
        statement,
        {'p': project, 'rule': rule_key, 'cap': TOTAL_CAP + 1},
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)


async def rows_of_photos(
    session: AsyncSession, rule_key: int, photo_keys: Sequence[int]
) -> list[CandidateRow]:
    """Every candidate row of the rule on the photos, a photo's best first."""
    if not photo_keys:
        return []
    found = await session.execute(_ROWS_OF_PHOTOS, {'rule': rule_key, 'photos': sorted(photo_keys)})
    return [
        CandidateRow(
            int(r.photo_key),
            None if r.face_key is None else int(r.face_key),
            None if r.face_id is None else to_wire(r.face_id),
            str(r.evidence),
            float(r.score),
        )
        for r in found
    ]


async def last_audits(
    session: AsyncSession, rule_keys: Sequence[int]
) -> dict[int, tuple[dt.datetime, str]]:
    """The time and state of each rule's newest audit row; a rule with none is absent."""
    if not rule_keys:
        return {}
    found = await session.execute(_LAST_AUDIT, {'rules': sorted(rule_keys)})
    return {int(r.rule_key): (r.run_at, str(r.sweep_state)) for r in found}


async def person_rules(session: AsyncSession, project: uuid.UUID) -> list[PersonRule]:
    """The enabled person rules of the library, in key order."""
    found = await session.execute(_PERSON_RULES, {'p': project})
    return [PersonRule(int(r.rule_key), r.rule_id, int(r.person)) for r in found if r.person]


async def rule_ref(session: AsyncSession, project: uuid.UUID, rule_id: uuid.UUID) -> RuleRef | None:
    """The key and subject kind of the rule with this wire id, or ``None`` when the library has no
    such rule (``uq_exclusion_rules_rule_id``)."""
    found = (await session.execute(_RULE_REF, {'p': project, 'rule_id': rule_id})).first()
    if found is None:
        return None
    return RuleRef(int(found.rule_key), str(found.subject_kind), found.rule_id)


async def person_rule(
    session: AsyncSession, project: uuid.UUID, rule_id: uuid.UUID
) -> PersonRule | None:
    """The person rule with this wire id, or ``None`` (no such rule, or not a person rule)."""
    found = (await session.execute(_PERSON_RULE, {'p': project, 'rule_id': rule_id})).first()
    if found is None or not found.person:
        return None
    return PersonRule(int(found.rule_key), found.rule_id, int(found.person))


async def write_audit(
    session: AsyncSession,
    project: uuid.UUID,
    rule_key: int,
    counts: AuditCounts,
    *,
    thresholds: Mapping[str, float],
    face_model: str | None,
    state: str,
) -> bool:
    """One audit row: counts, the numbers used and the face model, never an id or a name. ``False``
    when the rule is gone."""
    found = await session.execute(
        _INSERT_AUDIT,
        {
            'p': project,
            'rule': rule_key,
            'excluded': counts.n_photos_excluded,
            'candidates': counts.n_candidates,
            'reviewed': counts.n_reviewed,
            'pending': counts.n_pending_faces,
            'thresholds': json.dumps(dict(thresholds)),
            'face_model': face_model,
            'state': state,
        },
    )
    return found.first() is not None

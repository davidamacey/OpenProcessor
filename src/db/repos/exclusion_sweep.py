"""The SQL of the person-rule recall: a person's seed faces, the photos with the person close by in
time, the candidate rows a sweep writes, and the persons a person has changed since a sweep.

Every function takes a session inside ``project_tx`` and never commits; every read is by set and names
its index (the plans are checked by ``tests/db/test_exclusion_sweep_plans.py``). The nearest-neighbour
search itself is :func:`src.services.vector_index.search.search_space`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.domain.fold_face import ASSIGNED, CONFIRMED, SUGGESTED


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
OWNING = (ASSIGNED, CONFIRMED)
"""The ``face_state.person_state`` values that make a face a person's own (the seeds, the context)."""
COVERING = (ASSIGNED, CONFIRMED, SUGGESTED)
"""The states by which a person rule already covers a face's photo (the person predicate)."""
PERSON_DECISIONS = ('face_confirmed', 'face_rejected', 'entity_merged')
"""The claims by which a person changes who a person is; a new machine assignment is not one (the
assignment step writes its candidates itself)."""

# The person's own faces, best detected first (ix_face_state_person_entity_key; faces by primary key).
_SEEDS = text(
    'SELECT fs.face_key FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
    'WHERE fs.project_id = :p AND fs.person_entity_key = :person '
    'AND fs.person_state = ANY(:states) ORDER BY f.det_score DESC NULLS LAST, fs.face_key LIMIT :limit'
).bindparams(bindparam('states', type_=ARRAY(Text())))

# The prototype faces of the person that it still owns (primary key of entity_edges, led by
# entity_key; face_state by primary key).
_PROTOTYPES = text(
    'SELECT e.subject_key AS face_key FROM entity_edges e '
    'JOIN analysers a ON a.analyser_id = e.analyser_id '
    'JOIN face_state fs ON fs.face_key = e.subject_key '
    "WHERE e.entity_key = :person AND e.project_id = :p AND e.subject_kind = 'face' "
    "AND a.kind = 'face_grouping' AND a.name = 'face_prototype' "
    'AND fs.person_entity_key = :person AND fs.person_state = ANY(:states) '
    'ORDER BY e.subject_key LIMIT :limit'
).bindparams(bindparam('states', type_=ARRAY(Text())))

# Which of some photos have a photo of the person within :window seconds of their own capture time:
# for each photo of the page one probe of the capture-time range reads ix_photo_state_taken, the
# person's face in a photo found there ix_faces_photo_key and the primary key of face_state.
# ``timestamp - interval`` and ``make_interval`` are not leakproof, so under row-level security a qual
# holding them is never an index condition (https://www.postgresql.org/docs/18/ddl-rowsecurity.html):
# the window's bounds are computed once per photo in a MATERIALIZED CTE
# (https://www.postgresql.org/docs/18/queries-with.html) and the range is two plain comparisons. The probe
# is a LATERAL subquery with a LIMIT, which the planner does not flatten into a semi-join
# (https://www.postgresql.org/docs/18/queries-table-expressions.html#QUERIES-LATERAL): as an ``EXISTS`` it
# started from the person's own faces and, for a person with tens of thousands, read ``faces`` and
# ``photo_state`` whole for every page (tests/db/test_exclusion_sweep_plans.py).
_CONTEXT_LINKED = text(
    'WITH c AS MATERIALIZED (SELECT photo_key, '
    'taken_local - make_interval(secs => :window) AS window_from, '
    'taken_local + make_interval(secs => :window) AS window_to '
    'FROM photo_state WHERE photo_key = ANY(:photos) AND project_id = :p '
    'AND taken_local IS NOT NULL) '
    'SELECT c.photo_key FROM c CROSS JOIN LATERAL ('
    'SELECT 1 FROM photo_state o WHERE o.project_id = :p AND o.photo_key <> c.photo_key '
    'AND o.taken_local BETWEEN c.window_from AND c.window_to AND EXISTS ('
    'SELECT 1 FROM faces xf JOIN face_state xfs ON xfs.face_key = xf.face_key '
    'WHERE xf.photo_key = o.photo_key AND xfs.person_entity_key = :person '
    'AND xfs.person_state = ANY(:states)) LIMIT 1) near'
).bindparams(bindparam('photos', type_=_KEYS), bindparam('states', type_=ARRAY(Text())))

# The rule row, shared: a delete of the rule waits for the writing transaction and the sweep sees a
# delete that went first (primary key of exclusion_rules).
_LOCK_RULE = text(
    'SELECT rule_key FROM exclusion_rules WHERE project_id = :p AND rule_key = :rule FOR KEY SHARE'
)

# The candidates of a sweep, one row per (photo, face): a photo the person's own face already covers
# is no candidate (ix_faces_photo_key, primary key of face_state); a repeat with the same score writes
# nothing (the unique index of exclusion_candidates, which leads with rule_key).
# upsert kept as written: already guarded by IS DISTINCT FROM; it is INSERT ... SELECT over arrays with RETURNING, not a row mapping
_UPSERT = text(
    'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, face_key, evidence, score) '
    'SELECT :p, :rule, u.photo_key, u.face_key, u.evidence, u.score FROM unnest('
    'CAST(:photos AS bigint[]), CAST(:faces AS bigint[]), CAST(:evidence AS text[]), '
    'CAST(:scores AS real[])) AS u(photo_key, face_key, evidence, score) '
    'WHERE NOT EXISTS (SELECT 1 FROM faces xf JOIN face_state xfs ON xfs.face_key = xf.face_key '
    'WHERE xf.photo_key = u.photo_key AND xfs.person_entity_key = :person '
    'AND xfs.person_state = ANY(:states)) '
    'ON CONFLICT (rule_key, photo_key, evidence, face_key) DO UPDATE SET score = EXCLUDED.score '
    'WHERE exclusion_candidates.score IS DISTINCT FROM EXCLUDED.score RETURNING candidate_key'
).bindparams(bindparam('states', type_=ARRAY(Text())))

# The rules whose person has had a decision since the rule's last audit: the claims about a person
# (ix_claims_entity, led by subject_entity_key).
_CHANGED_RULES = text(
    'SELECT w.rule FROM unnest(CAST(:rules AS bigint[]), CAST(:persons AS bigint[]), '
    'CAST(:since AS timestamptz[])) AS w(rule, person, since) WHERE EXISTS (SELECT 1 FROM claims c '
    'WHERE c.subject_entity_key = w.person AND c.at > w.since AND c.kind = ANY(:kinds))'
).bindparams(bindparam('kinds', type_=ARRAY(Text())))


async def seed_faces(
    session: AsyncSession, project: uuid.UUID, person: int, *, limit: int
) -> list[int]:
    """Up to ``limit`` of the person's own faces, the best detected first."""
    found = await session.execute(
        _SEEDS, {'p': project, 'person': person, 'states': list(OWNING), 'limit': limit}
    )
    return [int(k) for k in found.scalars()]


async def prototype_faces(
    session: AsyncSession, project: uuid.UUID, person: int, *, limit: int
) -> list[int]:
    """Up to ``limit`` prototype faces of the person that it still owns."""
    found = await session.execute(
        _PROTOTYPES, {'p': project, 'person': person, 'states': list(OWNING), 'limit': limit}
    )
    return [int(k) for k in found.scalars()]


async def photos_near_person(
    session: AsyncSession,
    project: uuid.UUID,
    person: int,
    photos: Sequence[int],
    *,
    window_s: int,
) -> set[int]:
    """The photos among ``photos`` taken within ``window_s`` seconds of a photo of the person's own."""
    if not photos:
        return set()
    found = await session.execute(
        _CONTEXT_LINKED,
        {
            'p': project,
            'person': person,
            'photos': sorted(set(photos)),
            'window': window_s,
            'states': list(OWNING),
        },
    )
    return {int(k) for k in found.scalars()}


async def lock_rule(session: AsyncSession, project: uuid.UUID, rule_key: int) -> bool:
    """Share the rule's row to the end of the transaction; ``False`` when the rule is gone."""
    found = await session.execute(_LOCK_RULE, {'p': project, 'rule': rule_key})
    return found.first() is not None


async def write_candidates(
    session: AsyncSession,
    project: uuid.UUID,
    rule_key: int,
    person: int,
    rows: Sequence[tuple[int, int, str, float]],
) -> int:
    """Insert or re-score ``(photo_key, face_key, evidence, score)`` rows; how many rows changed."""
    if not rows:
        return 0
    photos, faces, evidence, scores = (list(c) for c in zip(*rows, strict=True))
    found = await session.execute(
        _UPSERT,
        {
            'p': project,
            'rule': rule_key,
            'person': person,
            'photos': photos,
            'faces': faces,
            'evidence': evidence,
            'scores': scores,
            'states': list(COVERING),
        },
    )
    return len(found.all())


async def changed_rules(
    session: AsyncSession, checked: Sequence[tuple[int, int, dt.datetime]]
) -> set[int]:
    """The rules of ``checked`` (rule key, person key, time of the rule's last audit) whose person
    has a decision newer than that time."""
    if not checked:
        return set()
    found = await session.execute(
        _CHANGED_RULES,
        {
            'rules': [c[0] for c in checked],
            'persons': [c[1] for c in checked],
            'since': [c[2] for c in checked],
            'kinds': list(PERSON_DECISIONS),
        },
    )
    return {int(k) for k in found.scalars()}


__all__ = [
    'COVERING',
    'OWNING',
    'changed_rules',
    'lock_rule',
    'photos_near_person',
    'prototype_faces',
    'seed_faces',
    'write_candidates',
]

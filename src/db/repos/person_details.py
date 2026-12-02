"""``person_details``: the writer the entity fold calls and the read by keys.

:func:`store_person_details` is called only by :func:`src.db.repos.gallery_state.store_entity_states` with the
claims it loaded, so a birth date and a pin are written in the transaction of their claim and an undo or a
withdraw (routed by subject kind to that writer) reaches them. A person with neither a
``person_birth_date_set`` nor a ``person_pinned_set`` claim has no row to write or delete, so the writer costs
nothing for it. One row holds both: a person pinned with no birth date has a row whose date columns are null. PostgreSQL 18 INSERT, "ON CONFLICT Clause", for the upsert
(https://www.postgresql.org/docs/18/sql-insert.html).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Integer, bindparam, select, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.models.library_memories import PersonDetail
from src.db.repos.upserts import any_of, upsert_distinct
from src.domain.claim_kinds import ClaimKind
from src.domain.fold_entity import fold_birth_date, fold_pinned_at
from src.domain.fold_gallery_state import BirthDateRow


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import Claim
    from src.domain.fold_gallery_state import EntityView

_KEYS = ARRAY(BigInteger())
# The rows of the touched persons that no longer hold a date (the primary key is the person).
_DELETE_STALE = text(
    """DELETE FROM person_details
WHERE project_id = :p AND entity_key = ANY(:persons) AND entity_key <> ALL(:keep)"""
).bindparams(
    bindparam('p', type_=UUID(as_uuid=True)),
    bindparam('persons', type_=_KEYS),
    bindparam('keep', type_=_KEYS),
)


_FIELD_KINDS = frozenset({ClaimKind.PERSON_BIRTH_DATE_SET, ClaimKind.PERSON_PINNED_SET})


async def store_person_details(
    session: AsyncSession,
    project: uuid.UUID,
    views: Mapping[int, EntityView],
    claims: Mapping[int, Sequence[Claim]],
    merged: Collection[int],
) -> int:
    """Refold the birth dates and pins of the persons in ``views`` (their field claims, withdraws included,
    as :func:`src.db.repos.claims.load_entity_claims` loads them) and make ``person_details`` match: the
    newest live date and the time of the newest live pin are written where they differ, and the row of a
    person that holds neither any more (all its claims withdrawn, cleared or let go) is deleted. A person
    in ``merged`` (given to another person) keeps no row: the survivor's own newest claims decide and
    nothing is copied. Only persons holding one of the two claim kinds can have a row, so the others are
    skipped. The rows written and deleted."""
    touched = sorted(
        k
        for k, v in views.items()
        if v.kind == 'person' and any(c.kind in _FIELD_KINDS for c in claims.get(k, ()))
    )
    if not touched:
        return 0
    rows = []
    for k in touched:
        if k in merged:
            continue
        date = fold_birth_date(views[k], claims[k])
        pinned_at = fold_pinned_at(views[k], claims[k])
        if date is None and pinned_at is None:
            continue
        rows.append(
            {
                'entity_key': k,
                'project_id': project,
                'birth_month': None if date is None else date.month,
                'birth_day': None if date is None else date.day,
                'birth_year': None if date is None else date.year,
                'pinned_at': pinned_at,
            }
        )
    deleted = await session.execute(
        _DELETE_STALE, {'p': project, 'persons': touched, 'keep': [r['entity_key'] for r in rows]}
    )
    written = await upsert_distinct(session, PersonDetail, rows, key=('entity_key',))
    return written + int(deleted.rowcount)  # type: ignore[attr-defined]  # a DML result


BY_PERSON_ID_SQL = text(
    """SELECT e.entity_id, d.birth_month, d.birth_day, d.birth_year
FROM entities e JOIN person_details d ON d.entity_key = e.entity_key
WHERE e.project_id = :p AND e.entity_id = ANY(:ids) AND d.birth_month IS NOT NULL"""
).bindparams(
    bindparam('p', type_=UUID(as_uuid=True)), bindparam('ids', type_=ARRAY(UUID(as_uuid=True)))
)


async def birth_dates_by_person_id(
    session: AsyncSession, project: uuid.UUID, person_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, BirthDateRow]:
    """The stored birth date of each person a wire id names, in one statement (``uq_entities_entity_id``,
    then the primary key of ``person_details``). A person with none is absent."""
    wanted = sorted(set(person_ids))
    if not wanted:
        return {}
    rows = await session.execute(BY_PERSON_ID_SQL, {'p': project, 'ids': wanted})
    return {r.entity_id: BirthDateRow(r.birth_month, r.birth_day, r.birth_year) for r in rows}


BIRTHDAYS_ON_SQL = text(
    """SELECT d.entity_key AS person_key, e.entity_id AS person_id, es.name, d.birth_year AS year
FROM person_details d
JOIN entity_state es ON es.entity_key = d.entity_key
JOIN entities e ON e.entity_key = d.entity_key
WHERE d.project_id = :project AND d.birth_month = :month AND d.birth_day = ANY(:days)
  AND es.kind = 'person' AND es.merged_into IS NULL AND es.name IS NOT NULL AND NOT es.hidden
  AND NOT (d.entity_key = ANY(:excluded))
ORDER BY d.entity_key"""
).bindparams(
    bindparam('project', type_=UUID(as_uuid=True)),
    bindparam('days', type_=ARRAY(Integer())),
    bindparam('excluded', type_=_KEYS),
)
"""Statement P1, the birthdays of a day: ``ix_person_details_birthday`` (``project_id``, ``birth_month``,
``birth_day``), then the primary keys of ``entity_state`` and ``entities`` for the few people it finds."""


@dataclass(frozen=True)
class BirthdayRow:
    """A named, shown person whose birth date falls on the day asked; ``year`` is ``None`` without a year."""

    person_key: int
    person_id: uuid.UUID
    name: str
    year: int | None


async def birthdays_on(
    session: AsyncSession,
    project: uuid.UUID,
    month: int,
    days: Sequence[int],
    excluded: Collection[int],
) -> list[BirthdayRow]:
    """The named, shown people born on ``month`` and one of ``days`` (two days for a common year's
    28 February, which holds the 29 February birthdays), except the people in ``excluded``. The caller
    resolves the rules; this reads no rule."""
    rows = await session.execute(
        BIRTHDAYS_ON_SQL,
        {
            'project': project,
            'month': month,
            'days': sorted(set(days)),
            'excluded': sorted(excluded),
        },
    )
    return [BirthdayRow(r.person_key, r.person_id, r.name, r.year) for r in rows]


BIRTHDAYS_IN_MONTHS_SQL = text(
    """SELECT d.entity_key AS person_key, d.birth_month AS month, d.birth_day AS day,
       d.birth_year AS year, es.name
FROM person_details d
JOIN entity_state es ON es.entity_key = d.entity_key
WHERE d.project_id = :project AND d.birth_month = ANY(:months)
  AND es.kind = 'person' AND es.merged_into IS NULL AND es.name IS NOT NULL AND NOT es.hidden
  AND NOT (d.entity_key = ANY(:excluded))
ORDER BY d.birth_month, d.birth_day, d.entity_key"""
).bindparams(
    bindparam('project', type_=UUID(as_uuid=True)),
    bindparam('months', type_=ARRAY(Integer())),
    bindparam('excluded', type_=_KEYS),
)
"""Statement P7, the birthdays of a set of months: ``ix_person_details_birthday`` (``project_id``,
``birth_month``), then the primary key of ``entity_state`` for the few people it finds."""


@dataclass(frozen=True)
class MonthBirthdayRow:
    """A named, shown person born in one of the months asked, with the stored day; ``year`` is ``None``
    without a year."""

    person_key: int
    month: int
    day: int
    year: int | None
    name: str


async def birthdays_in_months(
    session: AsyncSession,
    project: uuid.UUID,
    months: Sequence[int],
    excluded: Collection[int],
) -> list[MonthBirthdayRow]:
    """The named, shown people born in any of ``months`` (1 to 12), in one statement, except the people
    in ``excluded``, by month, day and person key. The caller resolves the rules and places a 29
    February birth date in a common year; this reads no rule."""
    if not months:
        return []
    rows = await session.execute(
        BIRTHDAYS_IN_MONTHS_SQL,
        {'project': project, 'months': sorted(set(months)), 'excluded': sorted(excluded)},
    )
    return [MonthBirthdayRow(r.person_key, r.month, r.day, r.year, r.name) for r in rows]


async def read_birth_dates(
    session: AsyncSession, person_keys: Iterable[int]
) -> dict[int, BirthDateRow]:
    """The stored birth date of each person that has one, by set (the primary key). A person with none is
    absent."""
    wanted = sorted(set(person_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(
            PersonDetail.entity_key,
            PersonDetail.birth_month,
            PersonDetail.birth_day,
            PersonDetail.birth_year,
        ).where(any_of(PersonDetail.entity_key, wanted))
    )
    return {
        r.entity_key: BirthDateRow(r.birth_month, r.birth_day, r.birth_year)
        for r in rows
        if r.birth_month is not None and r.birth_day is not None
    }

"""Reads that serve memories: the list page, one memory, its chapters, its eligible photos and covers.

Every function takes a session inside ``project_tx``. A memory's photos are its ``membership_state`` rows
(the generator's edges folded with a person's additions and removals), always joined to ``photo_state``
under the eligibility conjuncts of :mod:`src.services.library.memories.eligibility`, so a rule added after
the build removes a photo from every answer at once.

Statements and the index each uses (the plan tests are ``tests/db/test_memory_plans.py``):

* ``list_page``: ``ix_memory_details_period`` (project, newest period first, keyset), the primary keys of
  ``entities`` and ``entity_state``. ``total``: the project's ``memory_details`` (the same index's project
  prefix), counted up to a cap by a ``LIMIT``, with one probe per memory for an eligible photo (``membership_state``
  by ``entity_key``: its primary key or the partial ``ix_membership_state_weight``, then the primary key of
  ``photo_state``); ``entity_state`` is joined, bounded by project and kind, only when the list is narrowed
  by state. ``kind_counts``: the statement of ``total`` with no kind, grouped by kind.
* ``memory_row``: ``uq_entities_entity_id`` (project, wire id), then the primary keys of ``memory_details``
  and ``entity_state``. ``rows_by_keys``: the same card by the primary keys, ``= ANY(keys)``.
* ``chapters``: the primary key of ``memory_chapters`` (leads with ``entity_key``).
* ``member_page``, ``members_among``, ``eligible_covers``: ``membership_state`` by ``entity_key`` (its
  primary key, or a partial index that leads with it), the primary keys of ``photo_state`` and ``memory_member_details``.
* ``added_count`` (the photos a person added that still pass): ``membership_state`` by ``entity_key``, the primary key of
  ``photo_state``.
* ``member_days`` and ``candidate_page`` (the photos a memory could take): the members' days from ``membership_state`` by
  ``entity_key`` and the primary key of ``photo_state``; then ``ix_photo_state_taken (project_id, taken_local DESC, ...)``
  probed once per range, the primary key of ``membership_state`` per photo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.cover_ready import COVER_READY
from src.db.repos.entity_words import title_match
from src.db.repos.library_memory_reads import NOT_ABOUT_EXCLUDED, and_conjuncts


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

TOTAL_CAP = 10_000
# the titles a person typed or a calendar entry gave: the only ones a search may match while a stored generated
# title can still name a town the location policy no longer allows
_TYPED_TITLE = "AND (d.title_source = 'calendar' OR es.name IS DISTINCT FROM e.machine_name) "
_CARD = (
    'SELECT d.entity_key, e.entity_id, d.kind, es.name, e.machine_name, d.subtitle, es.description, d.period_start, '
    'd.period_end, d.mood, d.title_source, d.reasons, es.state, d.seen_at, es.cover_photo_key, '
    'es.revision, d.stage, d.n_new_photos, d.score_terms FROM memory_details d JOIN entities e ON e.entity_key = d.entity_key '
    'JOIN entity_state es ON es.entity_key = d.entity_key '
)


@dataclass(frozen=True)
class MemoryRow:
    entity_key: int
    entity_id: uuid.UUID
    kind: str
    name: str | None
    machine_name: str | None
    """The generator's title; a ``name`` that differs is one a person typed."""
    subtitle: str | None
    description: str | None
    period_start: dt.date
    period_end: dt.date
    mood: str | None
    title_source: str
    reasons: Any
    state: str
    seen_at: dt.datetime | None
    cover_photo_key: int | None
    revision: int
    stage: str
    n_new_photos: int
    score_terms: Mapping[str, float] | None


@dataclass(frozen=True)
class ChapterRow:
    idx: int
    title: str
    caption: str | None


@dataclass(frozen=True)
class MemberRow:
    """One eligible photo of a memory; the chapter columns are empty for a photo a person added."""

    photo_key: int
    chapter_idx: int | None
    role: str | None
    caption: str | None
    reasons: Any


_FILTERS = (
    'AND (CAST(:state AS text) IS NULL OR es.state = CAST(:state AS text)) '
    'AND (CAST(:kind AS text) IS NULL OR d.kind = CAST(:kind AS text)) '
    'AND d.stage = :stage '
)


async def list_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    state: str | None,
    kind: str | None,
    stage: str,
    after: tuple[dt.date, int] | None,
    limit: int,
    excluded: Collection[int],
    title_q: str | None = None,
    typed_titles_only: bool = False,
) -> list[MemoryRow]:
    """A page of the memories of one ``stage``, newest period first, after a keyset position. ``title_q``
    (:func:`src.domain.title_words.title_prefix_query`) keeps the memories whose title begins with its
    words (through ``ix_entity_state_words``); with ``typed_titles_only`` a generated title is not
    searched. A memory about one of the ``excluded`` persons, or about a group
    with one among its members, is left out (:data:`NOT_ABOUT_EXCLUDED`)."""
    titled = '' if title_q is None else _title_conjuncts(typed_titles_only)
    rows = await session.execute(
        text(
            f'{_CARD}WHERE d.project_id = :project {_FILTERS}{titled}'  # nosec B608  constant fragments; values are bound
            f'{NOT_ABOUT_EXCLUDED} '
            'AND (CAST(:after_start AS date) IS NULL '
            'OR (d.period_start, d.entity_key) < (CAST(:after_start AS date), :after_key)) '
            'ORDER BY d.period_start DESC, d.entity_key DESC LIMIT :limit'
        ),
        {
            'project': project,
            'state': state,
            'kind': kind,
            'stage': stage,
            'after_start': None if after is None else after[0],
            'after_key': 0 if after is None else after[1],
            'limit': limit,
            'excluded_persons': sorted(set(excluded)),
            **({} if title_q is None else {'title_q': title_q}),
        },
    )
    return [MemoryRow(**dict(r._mapping)) for r in rows]


def _title_conjuncts(typed_titles_only: bool) -> str:
    """The conjuncts of a title search (``:title_q`` bound); ``es`` and, with ``typed_titles_only``, ``d`` and
    ``e`` are in scope."""
    return (
        f'AND {title_match("d.entity_key", "es.name")} {_TYPED_TITLE if typed_titles_only else ""}'
    )


def _served(
    state: str | None,
    where: Sequence[str],
    *,
    titled: bool = False,
    typed_titles_only: bool = False,
) -> str:
    """The memories the list would serve, up to the cap: ``total`` counts them, ``kind_counts`` groups them.
    One probe with LIMIT 1 per memory: the planner cannot turn it into a scan of every membership."""
    by_state = (
        'JOIN entity_state es ON es.entity_key = d.entity_key AND es.project_id = :project '
        "AND es.kind = 'memory' "
        + ('AND es.state = CAST(:state AS text) ' if state is not None else '')
        + (_title_conjuncts(typed_titles_only) if titled else '')
        if state is not None or titled
        else ''
    )
    if titled and typed_titles_only:
        by_state = f'JOIN entities e ON e.entity_key = d.entity_key {by_state}'
    return (
        f'SELECT d.kind FROM memory_details d {by_state}'  # nosec B608  constant fragments; values are bound
        'JOIN LATERAL (SELECT 1 FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = d.entity_key AND m.project_id = :project AND m.subject_kind = 'photo'"
        f'{and_conjuncts(where)} LIMIT 1) shown ON true '
        'WHERE d.project_id = :project AND (CAST(:kind AS text) IS NULL OR d.kind = CAST(:kind AS text)) '
        f'AND d.stage = :stage {NOT_ABOUT_EXCLUDED} LIMIT :cap'
    )


def _served_params(
    project: uuid.UUID,
    state: str | None,
    kind: str | None,
    stage: str,
    params: Mapping[str, Any],
    excluded: Collection[int],
    title_q: str | None = None,
) -> dict[str, Any]:
    return {
        **params,
        'excluded_persons': sorted(set(excluded)),
        **({} if title_q is None else {'title_q': title_q}),
        'project': project,
        'kind': kind,
        'stage': stage,
        'cap': TOTAL_CAP + 1,
        **({} if state is None else {'state': state}),
    }


async def total(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    state: str | None,
    kind: str | None,
    stage: str,
    where: Sequence[str],
    params: Mapping[str, Any],
    excluded: Collection[int],
    title_q: str | None = None,
    typed_titles_only: bool = False,
) -> tuple[int, bool]:
    """How many memories the list would serve, counted up to :data:`TOTAL_CAP`; whether there are more.

    A memory counts only when at least one of its photos passes the eligibility conjuncts now, so the
    number never includes a memory whose photos are all hidden by a rule, a trash or a stack (a count
    never reveals what the list does not show). The state of a memory is read (``entity_state``, bounded
    by project and kind) only when the list is narrowed by it or by a title query ``title_q``."""
    served = _served(state, where, titled=title_q is not None, typed_titles_only=typed_titles_only)
    sql = f'SELECT count(*) FROM ({served}) c'  # nosec B608  constant fragments; values are bound
    value = (
        await session.execute(
            text(sql), _served_params(project, state, kind, stage, params, excluded, title_q)
        )
    ).scalar_one()
    return min(int(value), TOTAL_CAP), int(value) > TOTAL_CAP


async def kind_counts(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    state: str | None,
    stage: str,
    where: Sequence[str],
    params: Mapping[str, Any],
    excluded: Collection[int],
) -> dict[str, int]:
    """The memories the list would serve for ``state`` and ``stage``, counted per kind: the statement of
    :func:`total` (every kind, the same cap over all of them), grouped."""
    sql = f'SELECT c.kind, count(*) AS n FROM ({_served(state, where)}) c GROUP BY c.kind'  # nosec B608  constant fragments; values are bound
    rows = await session.execute(
        text(sql), _served_params(project, state, None, stage, params, excluded)
    )
    return {str(r.kind): int(r.n) for r in rows}


async def memory_row(
    session: AsyncSession, project: uuid.UUID, memory_id: uuid.UUID, excluded: Collection[int]
) -> MemoryRow | None:
    """The memory with this wire id (``None`` for another library's, a different kind of entity, or a memory about
    one of the ``excluded`` persons or about a group with one among its members: :data:`NOT_ABOUT_EXCLUDED`, the rule
    of every list)."""
    row = (
        await session.execute(
            text(
                f'{_CARD}WHERE e.project_id = :project AND e.entity_id = :memory_id {NOT_ABOUT_EXCLUDED}'
            ),  # nosec B608  constant fragments; values are bound
            {'project': project, 'memory_id': memory_id, 'excluded_persons': sorted(set(excluded))},
        )
    ).one_or_none()
    return None if row is None else MemoryRow(**dict(row._mapping))


CARDS_BY_KEYS_SQL = text(
    f'{_CARD}WHERE e.project_id = :project AND d.entity_key = ANY(CAST(:keys AS bigint[]))'  # nosec B608  constant fragments; values are bound
)


async def rows_by_keys(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> list[MemoryRow]:
    """The memories with these keys, in one statement (the primary keys of ``memory_details``, ``entities`` and
    ``entity_state``); a key that is not a memory of the project is absent."""
    if not entity_keys:
        return []
    rows = await session.execute(
        CARDS_BY_KEYS_SQL, {'project': project, 'keys': sorted(set(entity_keys))}
    )
    return [MemoryRow(**dict(r._mapping)) for r in rows]


async def chapters(session: AsyncSession, entity_key: int) -> list[ChapterRow]:
    rows = await session.execute(
        text(
            'SELECT idx, title, caption FROM memory_chapters WHERE entity_key = :entity ORDER BY idx'
        ),
        {'entity': entity_key},
    )
    return [ChapterRow(r.idx, r.title, r.caption) for r in rows]


async def member_page(
    session: AsyncSession,
    project: uuid.UUID,
    entity_key: int,
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[MemberRow]:
    """The first ``limit`` eligible photos of the memory in the generator's order (chapter, then place in
    it), the photos a person added last."""
    sql = (
        'SELECT m.subject_key AS photo_key, d.chapter_idx, d.role, d.caption, d.reasons '  # nosec B608  constant fragments; values are bound
        'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        'LEFT JOIN memory_member_details d ON d.entity_key = m.entity_key AND d.photo_key = m.subject_key '
        "WHERE m.entity_key = :entity AND m.project_id = :project AND m.subject_kind = 'photo'"
        f'{and_conjuncts(where)} '
        'ORDER BY d.chapter_idx NULLS LAST, d.position NULLS LAST, m.subject_key LIMIT :limit'
    )
    rows = await session.execute(
        text(sql), {**params, 'entity': entity_key, 'project': project, 'limit': limit}
    )
    return [MemberRow(r.photo_key, r.chapter_idx, r.role, r.caption, r.reasons) for r in rows]


async def members_among(
    session: AsyncSession, entity_key: int, photo_keys: Sequence[int]
) -> set[int]:
    """The photos among ``photo_keys`` that are members of the memory, whoever put them there: the
    generator's machine members are the ones a person takes out (the primary key of
    ``membership_state``)."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return set()
    rows = await session.execute(
        text(
            'SELECT subject_key FROM membership_state WHERE entity_key = :entity '
            "AND subject_kind = 'photo' AND subject_key = ANY(CAST(:keys AS bigint[]))"
        ),
        {'entity': entity_key, 'keys': wanted},
    )
    return {int(r.subject_key) for r in rows}


async def eligible_covers(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, int]:
    """One cover photo per memory, from its eligible photos: the person's chosen cover, else the
    generator's cover, then its key photos, then the first photo in order; a photo with a picture to show
    (:data:`COVER_READY`) before any other rule."""
    if not entity_keys:
        return {}
    sql = (
        'SELECT DISTINCT ON (m.entity_key) m.entity_key, m.subject_key AS photo_key '  # nosec B608  constant fragments; values are bound
        'FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        'JOIN entity_state es ON es.entity_key = m.entity_key '
        'LEFT JOIN memory_member_details d ON d.entity_key = m.entity_key AND d.photo_key = m.subject_key '
        "WHERE m.entity_key = ANY(CAST(:entities AS bigint[])) AND m.project_id = :project AND m.subject_kind = 'photo'"
        f'{and_conjuncts(where)} '
        f'ORDER BY m.entity_key, NOT {COVER_READY}, (m.subject_key = es.cover_photo_key) DESC, '
        "CASE d.role WHEN 'cover' THEN 0 WHEN 'key' THEN 1 ELSE 2 END, "
        'd.chapter_idx NULLS LAST, d.position NULLS LAST, m.subject_key'
    )
    rows = await session.execute(
        text(sql), {**params, 'entities': sorted(set(entity_keys)), 'project': project}
    )
    return {int(r.entity_key): int(r.photo_key) for r in rows}


MAX_MEMBER_DAYS = 400
"""The most days one candidates read looks at: a memory's own days, one range each."""


@dataclass(frozen=True)
class CandidateRow:
    """A photo a memory could take, with whether it is a utility photo."""

    photo_key: int
    taken_local: dt.datetime
    utility: bool


async def added_count(
    session: AsyncSession,
    project: uuid.UUID,
    entity_key: int,
    where: Sequence[str],
    params: Mapping[str, Any],
) -> int:
    """The members a person added to the memory that still pass the rule of an added photo (``where`` is
    the eligibility's ``added_where``, over ``membership_state m``)."""
    sql = (
        'SELECT count(*) FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '  # nosec B608  constant fragments; values are bound
        "WHERE m.entity_key = :entity AND m.project_id = :project AND m.subject_kind = 'photo'"
        f'{and_conjuncts(where)}'
    )
    found = await session.execute(text(sql), {**params, 'entity': entity_key, 'project': project})
    return int(found.scalar_one())


async def member_days(session: AsyncSession, project: uuid.UUID, entity_key: int) -> list[dt.date]:
    """The local days the memory's members were taken on, oldest first, at most :data:`MAX_MEMBER_DAYS`:
    the days of a memory, whatever kind it is."""
    rows = await session.execute(
        text(
            'SELECT DISTINCT CAST(s.taken_local AS date) AS day FROM membership_state m '
            'JOIN photo_state s ON s.photo_key = m.subject_key '
            "WHERE m.entity_key = :entity AND m.project_id = :project AND m.subject_kind = 'photo' "
            'AND s.taken_local IS NOT NULL ORDER BY day LIMIT :limit'
        ),
        {'entity': entity_key, 'project': project, 'limit': MAX_MEMBER_DAYS},
    )
    return [r.day for r in rows]


async def candidate_page(
    session: AsyncSession,
    project: uuid.UUID,
    entity_key: int,
    ranges: Sequence[tuple[dt.datetime, dt.datetime]],
    *,
    where: Sequence[str],
    utility: Sequence[str],
    params: Mapping[str, Any],
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[CandidateRow]:
    """A page of the photos taken in the half-open local ``ranges`` that are not members of the memory and
    pass ``where`` (the rule of an added photo), newest first after a keyset position; ``utility`` are the
    conjuncts a utility photo fails."""
    if not ranges:
        return []
    kept = ' AND '.join(utility) or 'TRUE'
    # row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
    sql = (
        f'SELECT s.photo_key, s.taken_local, NOT ({kept}) AS utility '  # nosec B608  constant fragments; values are bound
        'FROM unnest(CAST(:los AS timestamp[]), CAST(:his AS timestamp[])) AS r(lo, hi) '
        'JOIN photo_state s ON s.project_id = :project AND s.taken_local >= r.lo AND s.taken_local < r.hi '
        "LEFT JOIN membership_state m ON m.entity_key = :entity AND m.subject_kind = 'photo' "
        'AND m.subject_key = s.photo_key '
        f'WHERE m.subject_key IS NULL{and_conjuncts(where)} '
        'AND (CAST(:after_taken AS timestamp) IS NULL '
        'OR (s.taken_local, s.photo_key) < (CAST(:after_taken AS timestamp), :after_key)) '
        'ORDER BY s.taken_local DESC, s.photo_key DESC LIMIT :limit'
    )
    rows = await session.execute(
        text(sql),
        {
            **params,
            'project': project,
            'entity': entity_key,
            'los': [lo for lo, _hi in ranges],
            'his': [hi for _lo, hi in ranges],
            'after_taken': None if after is None else after[0],
            'after_key': 0 if after is None else after[1],
            'limit': limit,
        },
    )
    return [CandidateRow(int(r.photo_key), r.taken_local, bool(r.utility)) for r in rows]

"""Writes and bookkeeping reads of the memories build: the stored memories of a kind, what the person
already keeps, and the generator's rows (details, chapters, member details).

Every function takes a session inside ``project_tx``. The generator writes one memory per transaction:
the caller holds the memory's entity (rank 4) and then its photos (rank 5) first. A person's edits are
claims folded by :func:`src.db.repos.gallery_state.store_entity_states`; nothing here touches them.

Statements and the index each uses (the plan tests are ``tests/db/test_memory_plans.py``):

* ``stored_page``: ``ix_memory_details_period (project_id, period_start DESC, entity_key DESC)``, keyset;
  the primary keys of ``entity_state`` and ``entities`` for the state and the creation time.
* ``kind_history``, ``kept_photo_sets``: each reads the project's memories (all of
  them, or all of a kind: the build's bookkeeping), so the plan test names no index for them, only that
  no large table is scanned. ``memory_details`` is read by its project (``ix_memory_details_period``
  leads with ``project_id``); in ``kind_history`` and ``kept_photo_sets`` ``entity_state`` is bounded by
  ``project_id`` and ``kind = 'memory'`` in the join (``ix_entity_state_list``), never read whole; ``entities`` and ``memory_member_details`` by their
  primary keys.
* ``earlier_sets`` (statement C1, the twin test): ``ix_memory_details_period`` bounds the period range by
  ``period_start``; the primary keys of ``entity_state`` and ``memory_member_details`` (it leads with
  ``entity_key``). The plan test is in ``tests/db/test_memories8_plans.py``.
* ``held_by_photos`` (statement H1, what other memories hold of a pool): ``ix_memory_member_details_photo``
  by the photo keys, then the primary keys of ``memory_details`` and ``entity_state``. The plan test is in
  ``tests/db/test_memories8_plans.py``.
* ``orphans`` (statement O1, the reconcile of a rebuild): ``ix_memory_details_period`` (the project's
  memories, filtered by kind), the primary keys of ``entity_state`` and ``memory_member_details``; claims and
  renders are probes by the memory's key (``ix_claims_entity``, ``ix_renders_memory``). The plan test is in
  ``tests/db/test_memories8_plans.py``.
* ``twin_marks`` (statement O2, which of two twins stays): ``memory_details`` and ``entity_state`` by their
  primary keys for the keys named; claims, renders and the surfaced days are probes by the memory's key
  (``ix_claims_entity``, ``ix_renders_memory``, ``ix_memory_surfaced_entity``). The plan test is in
  ``tests/db/test_memories8_plans.py``.
* ``lock_cleanable`` (C2) and ``delete_cleanable`` (C3), the clean-up: ``memory_details`` by its primary
  key (keyset by entity key), ``entity_state`` and ``entities`` by theirs; the reasons to keep are probes
  by the memory's key: ``ix_claims_entity``, ``ix_renders_memory``, ``ix_memory_surfaced_entity``. The plan
  test is in ``tests/db/test_memories8_plans.py``. C3 is the only delete of a memory the machine makes; the
  cascade of ``entities`` takes its details, chapters, member details, timeline, state, memberships,
  edges and surfaced days.
* ``mark_seen``, ``mark_ready``, ``set_new_photo_count``: the primary key of ``memory_details``.
* ``edge_photos``, ``delete_edges_except``: the primary key of ``entity_edges`` (leads with ``entity_key``).
* ``rename_machines``: the primary key of ``entities``.
* ``machine_titles`` (statement T1): reads the project's memories by ``memory_details.project_id``, keyset by
  entity key; ``entities`` by its primary key.
* ``retitle_chapters``: the primary key of ``memory_chapters`` (leads with ``entity_key``), for every named
  memory in one statement.
* ``write_details``: the primary key of ``memory_details`` (upsert). ``replace_chapters`` and
  ``replace_members``: the primary keys of ``memory_chapters`` and ``memory_member_details`` (both lead
  with ``entity_key``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, insert, text

from src.db.models.library_advanced import MemberDetail, MemoryChapter, MemoryDetail
from src.db.repos.upserts import any_of, upsert_distinct
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class StoredMemory:
    entity_key: int
    kind: str
    subject: str | None
    period_start: dt.date
    period_end: dt.date
    state: str
    seen_at: dt.datetime | None
    stage: str = 'ready'
    ready_at: dt.datetime | None = None
    built_at: dt.datetime | None = None
    generator_version: str = ''
    """The rules the memory was made under (``memories/<n>``); empty when unknown."""


@dataclass(frozen=True)
class KindHistory:
    """How a kind did with the person: how many were dismissed and when one was last seen."""

    n_dismissed: int
    last_seen: dt.datetime | None


async def stored_page(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    after: tuple[dt.date, int] | None,
    limit: int,
) -> list[StoredMemory]:
    """A page of the memories of ``kind``, newest period first, after a keyset position.

    The state of each memory is read by key (``pk_entity_state``) for the rows of the page: the
    row policy's ``OR`` over two ``InitPlan`` values makes the planner guess a quarter of each
    table away, which tipped a hash join over every ``entity_state`` row and a sort of the
    memories against the walk of ``ix_memory_details_period`` that ends at the ``LIMIT``; a
    ``LIMIT 1`` lateral read cannot be folded into the join
    (https://www.postgresql.org/docs/18/ddl-rowsecurity.html,
    https://www.postgresql.org/docs/18/planner-stats.html)."""
    # row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
    rows = await session.execute(
        text(
            "SELECT d.entity_key, d.kind, d.reasons->>'subject' AS subject, d.period_start, "
            'd.period_end, s.state, d.seen_at, d.stage, d.ready_at, d.built_at, d.generator_version '
            'FROM memory_details d '
            'CROSS JOIN LATERAL (SELECT e.state FROM entity_state e '
            'WHERE e.entity_key = d.entity_key LIMIT 1) s '
            'WHERE d.project_id = :project AND d.kind = :kind '
            'AND (CAST(:after_start AS date) IS NULL '
            'OR (d.period_start, d.entity_key) < (CAST(:after_start AS date), :after_key)) '
            'ORDER BY d.period_start DESC, d.entity_key DESC LIMIT :limit'
        ),
        {
            'project': project,
            'kind': kind,
            'after_start': None if after is None else after[0],
            'after_key': 0 if after is None else after[1],
            'limit': limit,
        },
    )
    return [StoredMemory(**dict(r._mapping)) for r in rows]


async def kind_history(session: AsyncSession, project: uuid.UUID, kind: str) -> KindHistory:
    """The dismissed count and the latest ``seen_at`` of the memories of ``kind``."""
    row = (
        await session.execute(
            text(
                "SELECT count(*) FILTER (WHERE s.state = 'dismissed') AS n_dismissed, "
                'max(d.seen_at) AS last_seen FROM memory_details d '
                'JOIN entity_state s ON s.entity_key = d.entity_key '
                "AND s.project_id = :project AND s.kind = 'memory' "
                'WHERE d.project_id = :project AND d.kind = :kind'
            ),
            {'project': project, 'kind': kind},
        )
    ).one()
    return KindHistory(int(row.n_dismissed), row.last_seen)


async def kept_photo_sets(
    session: AsyncSession, project: uuid.UUID, seen_since: dt.datetime
) -> list[frozenset[int]]:
    """The photos of every memory the person saved or saw since ``seen_since``, one set each: a new
    memory that shares most of its photos with one of them is not offered."""
    rows = await session.execute(
        text(
            'SELECT m.entity_key, m.photo_key FROM memory_details d '
            'JOIN entity_state s ON s.entity_key = d.entity_key '
            "AND s.project_id = :project AND s.kind = 'memory' "
            'JOIN memory_member_details m ON m.entity_key = d.entity_key '
            "WHERE d.project_id = :project AND (s.state = 'saved' OR d.seen_at >= :since)"
        ),
        {'project': project, 'since': seen_since},
    )
    sets: dict[int, set[int]] = {}
    for r in rows:
        sets.setdefault(r.entity_key, set()).add(r.photo_key)
    return [frozenset(photos) for photos in sets.values()]


@dataclass(frozen=True)
class EarlierSet:
    """The photos of a stored, not dismissed memory of an earlier kind of the catalogue order."""

    entity_key: int
    period_start: dt.date
    period_end: dt.date
    photos: frozenset[int]


# Statement C1 (lane L-M1b): the photos of the stored, not dismissed memories of the earlier kinds whose period
# touches a range. ``ix_memory_details_period`` bounds the range by ``period_start``; ``entity_state`` and
# ``memory_member_details`` by their primary keys. Never ``membership_state``.
EARLIER_SETS_SQL = text(
    'SELECT d.entity_key, d.period_start, d.period_end, m.photo_key FROM memory_details d '
    'JOIN entity_state s ON s.entity_key = d.entity_key '
    'JOIN memory_member_details m ON m.entity_key = d.entity_key '
    'WHERE d.project_id = :project AND d.kind = ANY(CAST(:kinds AS text[])) '
    "AND d.period_start <= :hi AND d.period_end >= :lo AND s.state <> 'dismissed'"
)


async def earlier_sets(
    session: AsyncSession, project: uuid.UUID, kinds: Sequence[str], lo: dt.date, hi: dt.date
) -> list[EarlierSet]:
    """The photo sets the twin test of a slice compares with (statement C1), read once per slice."""
    if not kinds:
        return []
    rows = await session.execute(
        EARLIER_SETS_SQL, {'project': project, 'kinds': list(kinds), 'lo': lo, 'hi': hi}
    )
    found: dict[int, tuple[dt.date, dt.date, set[int]]] = {}
    for r in rows:
        found.setdefault(r.entity_key, (r.period_start, r.period_end, set()))[2].add(r.photo_key)
    return [EarlierSet(k, a, b, frozenset(p)) for k, (a, b, p) in found.items()]


@dataclass(frozen=True)
class HeldPhoto:
    """A photo of a pool that a stored, not dismissed memory holds as a pick; ``cover``: it is that memory's cover."""

    entity_key: int
    kind: str
    photo_key: int
    cover: bool


# Statement H1: the picks of the stored, not dismissed memories among a pool's photos. ``ix_memory_member_details_photo``
# finds the picks by photo key; ``memory_details`` and ``entity_state`` are read by their primary keys.
HELD_BY_PHOTOS_SQL = text(
    "SELECT m.entity_key, d.kind, m.photo_key, m.role = 'cover' AS cover FROM memory_member_details m "
    'JOIN memory_details d ON d.entity_key = m.entity_key '
    'JOIN entity_state s ON s.entity_key = m.entity_key '
    "WHERE d.project_id = :project AND m.photo_key = ANY(CAST(:keys AS bigint[])) AND s.state <> 'dismissed'"
)


async def held_by_photos(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[HeldPhoto]:
    """Which of ``photo_keys`` other stored memories hold as picks (statement H1): one set read for a pool."""
    if not photo_keys:
        return []
    rows = await session.execute(HELD_BY_PHOTOS_SQL, {'project': project, 'keys': list(photo_keys)})
    return [HeldPhoto(r.entity_key, r.kind, r.photo_key, r.cover) for r in rows]


@dataclass(frozen=True)
class Orphan:
    """A stored, not dismissed memory of a kind whose subject no candidate of tonight carries, with its
    photos. ``untouched``: the machine suggested it and no claim (live or withdrawn) and no render names it."""

    entity_key: int
    period_start: dt.date
    period_end: dt.date
    untouched: bool
    photos: frozenset[int]


@dataclass(frozen=True)
class CleanTerms:
    """The bound values of the clean-up: the kinds whose slices ran, tonight's subjects of those kinds,
    the two cut-offs of ``lifecycle.stale_days`` and the memories retired as the twin of a kept one (the age,
    subject and surfaced terms do not apply to them)."""

    kinds: tuple[str, ...]
    present: tuple[str, ...]
    built_before: dt.datetime
    surfaced_after: dt.date
    superseded: tuple[int, ...] = ()

    def params(self, project: uuid.UUID) -> dict[str, Any]:
        return {
            'project': project,
            'kinds': list(self.kinds),
            'present': list(self.present),
            'built_before': self.built_before,
            'surfaced_after': self.surfaced_after,
            'superseded': list(self.superseded),
        }


# The two reasons to keep a memory the machine made, written once for the clean-up and the reconcile: a
# claim names it (live or withdrawn: ``ix_claims_entity``) or a render does (``ix_renders_memory``).
_NO_CLAIM_NO_RENDER = (
    'NOT EXISTS (SELECT 1 FROM claims c WHERE c.subject_entity_key = d.entity_key) '
    'AND NOT EXISTS (SELECT 1 FROM renders r WHERE r.memory_entity_key = d.entity_key)'
)
# The memory has a subject and no candidate of tonight carries it.
_SUBJECT_GONE = (
    "d.reasons->>'subject' IS NOT NULL "
    'AND NOT EXISTS (SELECT 1 FROM unnest(CAST(:present AS text[])) AS t(subject) '
    "WHERE t.subject = d.reasons->>'subject')"
)
# The probes by the memory's key of a person's touch (``ix_claims_entity``, ``ix_renders_memory``). LIMIT 1
# keeps each a lateral index probe: as a NOT EXISTS in the select list the planner may read the whole of
# ``renders`` into a hash instead.
_TOUCH_PROBES = (
    'LEFT JOIN LATERAL (SELECT 1 AS hit FROM claims c WHERE c.subject_entity_key = d.entity_key LIMIT 1) cl ON true '
    'LEFT JOIN LATERAL (SELECT 1 AS hit FROM renders r WHERE r.memory_entity_key = d.entity_key LIMIT 1) rn ON true '
)
_UNTOUCHED = "(s.state = 'suggested' AND cl.hit IS NULL AND rn.hit IS NULL)"
# Statement O1: the photos of the stored, not dismissed memories of one kind whose subject is gone, and whether
# a person (or a render) touched each. ``ix_memory_details_period`` reads the project's memories; the rest by key.
ORPHANS_SQL = text(
    f'SELECT d.entity_key, d.period_start, d.period_end, m.photo_key, {_UNTOUCHED} AS untouched '  # nosec B608  constant fragments; values are bound
    'FROM memory_details d JOIN entity_state s ON s.entity_key = d.entity_key '
    f'JOIN memory_member_details m ON m.entity_key = d.entity_key {_TOUCH_PROBES}'
    f"WHERE d.project_id = :project AND d.kind = :kind AND {_SUBJECT_GONE} AND s.state <> 'dismissed'"
)
# Statement O2: for memories named by key, whether a person touched each and whether it was ever shown
# (``ix_memory_surfaced_entity``): the facts that decide which of two twins stays.
TWIN_MARKS_SQL = text(
    f'SELECT d.entity_key, {_UNTOUCHED} AS untouched, sr.hit IS NOT NULL AS surfaced '  # nosec B608  constant fragments; values are bound
    'FROM memory_details d JOIN entity_state s ON s.entity_key = d.entity_key '
    f'{_TOUCH_PROBES}'
    'LEFT JOIN LATERAL (SELECT 1 AS hit FROM memory_surfaced m WHERE m.entity_key = d.entity_key LIMIT 1) sr ON true '
    'WHERE d.project_id = :project AND d.entity_key = ANY(CAST(:keys AS bigint[]))'
)


@dataclass(frozen=True)
class TwinMark:
    """Whether a memory is untouched by a person (suggested, no claim, no render) and was ever shown."""

    untouched: bool
    surfaced: bool


async def twin_marks(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, TwinMark]:
    """The :class:`TwinMark` of each of ``keys`` (statement O2)."""
    if not keys:
        return {}
    rows = await session.execute(TWIN_MARKS_SQL, {'project': project, 'keys': list(keys)})
    return {int(r.entity_key): TwinMark(bool(r.untouched), bool(r.surfaced)) for r in rows}


async def orphans(
    session: AsyncSession, project: uuid.UUID, kind: str, present: Sequence[str]
) -> list[Orphan]:
    """The stored memories of ``kind`` whose subject is not in ``present`` (statement O1), read once."""
    rows = await session.execute(
        ORPHANS_SQL, {'project': project, 'kind': kind, 'present': list(present)}
    )
    found: dict[int, tuple[dt.date, dt.date, bool, set[int]]] = {}
    for r in rows:
        found.setdefault(r.entity_key, (r.period_start, r.period_end, r.untouched, set()))[3].add(
            r.photo_key
        )
    return [Orphan(k, a, b, u, frozenset(p)) for k, (a, b, u, p) in found.items()]


# The clean-up rule of ``src.domain.memory_catalogue``, written once for both clean-up statements:
# suggested and untouched, and either retired as the twin of a kept memory (the build decided that, from who
# was shown and who is older, so the age, subject and surfaced terms do not apply) or built before the cut,
# not a subject of tonight and not surfaced after the cut (``ix_memory_surfaced_entity``).
_MAY_CLEAN = (
    'd.project_id = :project AND d.kind = ANY(CAST(:kinds AS text[])) '  # nosec B608  constant fragments; values are bound
    "AND s.state = 'suggested' "
    f'AND {_NO_CLAIM_NO_RENDER} '
    'AND (d.entity_key = ANY(CAST(:superseded AS bigint[])) OR ('
    'd.built_at < :built_before '
    f'AND {_SUBJECT_GONE} '
    'AND NOT EXISTS (SELECT 1 FROM memory_surfaced m WHERE m.entity_key = d.entity_key '
    'AND m.surfaced_on > :surfaced_after)))'
)
# Statement C2: lock a batch of the memories the rule lets go, keyset by entity key, skipping any a
# writer holds (a person's edit holds ``FOR NO KEY UPDATE``, a new claim or render ``FOR KEY SHARE``:
# both conflict with ``FOR UPDATE``).
LOCK_CLEANABLE_SQL = text(
    'SELECT e.entity_key FROM entities e '
    'JOIN memory_details d ON d.entity_key = e.entity_key '
    'JOIN entity_state s ON s.entity_key = e.entity_key '
    f'WHERE e.entity_key > :after AND {_MAY_CLEAN} '  # nosec B608  constant fragment; values are bound
    'ORDER BY e.entity_key LIMIT :limit FOR UPDATE OF e SKIP LOCKED'
)
# Statement C3: decide again and delete, in one statement with its own snapshot taken after C2's locks;
# the cascade of ``entities`` takes every row that hangs on the memory.
DELETE_CLEANABLE_SQL = text(
    'DELETE FROM entities e USING memory_details d JOIN entity_state s ON s.entity_key = d.entity_key '
    'WHERE e.entity_key = d.entity_key AND e.project_id = :project '
    f'AND e.entity_key = ANY(CAST(:keys AS bigint[])) AND {_MAY_CLEAN} '  # nosec B608  constant fragment; values are bound
    'RETURNING e.entity_key, e.entity_id, d.kind'
)


async def lock_cleanable(
    session: AsyncSession, project: uuid.UUID, terms: CleanTerms, after: int, limit: int
) -> list[int]:
    """Lock up to ``limit`` memories the clean-up may delete, after the key ``after`` (statement C2)."""
    rows = await session.execute(
        LOCK_CLEANABLE_SQL, {**terms.params(project), 'after': after, 'limit': limit}
    )
    return [int(r.entity_key) for r in rows]


@dataclass(frozen=True)
class GoneMemory:
    """A memory the clean-up deleted: its key, the id it was served under, and its kind."""

    entity_key: int
    memory_id: uuid.UUID
    kind: str


async def delete_cleanable(
    session: AsyncSession, project: uuid.UUID, terms: CleanTerms, keys: Sequence[int]
) -> list[GoneMemory]:
    """Delete those of the locked ``keys`` the rule still lets go (statement C3); each one gone."""
    if not keys:
        return []
    rows = await session.execute(
        DELETE_CLEANABLE_SQL, {**terms.params(project), 'keys': list(keys)}
    )
    return [GoneMemory(int(r.entity_key), r.entity_id, str(r.kind)) for r in rows]


async def mark_seen(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int], now: dt.datetime
) -> int:
    """Set ``seen_at`` on the memories not seen yet; the rows changed."""
    if not entity_keys:
        return 0
    result = await session.execute(
        text(
            'UPDATE memory_details SET seen_at = :now WHERE project_id = :project '
            'AND entity_key = ANY(CAST(:keys AS bigint[])) AND seen_at IS NULL'
        ),
        {'now': now, 'project': project, 'keys': sorted(set(entity_keys))},
    )
    return rows_affected(result)


async def set_new_photo_count(
    session: AsyncSession, project: uuid.UUID, entity_key: int, n: int
) -> bool:
    """Set ``n_new_photos`` of a saved memory (the only column the nightly build writes of it); ``False``
    when it already held ``n``. The primary key of ``memory_details``."""
    result = await session.execute(
        text(
            'UPDATE memory_details SET n_new_photos = :n WHERE project_id = :project '
            'AND entity_key = :key AND n_new_photos IS DISTINCT FROM :n'
        ),
        {'n': n, 'project': project, 'key': entity_key},
    )
    return bool(rows_affected(result))


async def mark_ready(
    session: AsyncSession, project: uuid.UUID, entity_key: int, now: dt.datetime
) -> bool:
    """Make the memory ready now (a person's "Finish now", or a saved draft whose quiet days have
    passed): ``stage`` ``ready`` and ``ready_at`` set once. ``False`` when it already was (the stored
    ``ready_at`` is kept). The primary key of ``memory_details``."""
    result = await session.execute(
        text(
            "UPDATE memory_details SET stage = 'ready', ready_at = :now WHERE project_id = :project "
            'AND entity_key = :key AND ready_at IS NULL'
        ),
        {'now': now, 'project': project, 'key': entity_key},
    )
    return bool(rows_affected(result))


async def edge_photos(session: AsyncSession, entity_key: int) -> list[tuple[int, int]]:
    """``(photo_key, analyser_id)`` of the machine edges of a memory (the primary key of
    ``entity_edges`` leads with ``entity_key``)."""
    rows = await session.execute(
        text(
            'SELECT subject_key, analyser_id FROM entity_edges '
            "WHERE entity_key = :entity AND subject_kind = 'photo'"
        ),
        {'entity': entity_key},
    )
    return [(int(r.subject_key), int(r.analyser_id)) for r in rows]


async def delete_edges_except(
    session: AsyncSession, entity_key: int, analyser_id: int, keep: Sequence[int] | set[int]
) -> int:
    """Delete every edge of the memory but those of ``analyser_id`` to a photo in ``keep``: edges of an
    older generator version go with it, so a new version never strands the old photos."""
    result = await session.execute(
        text(
            "DELETE FROM entity_edges WHERE entity_key = :entity AND subject_kind = 'photo' "
            'AND NOT (analyser_id = :analyser AND subject_key = ANY(CAST(:keep AS bigint[])))'
        ),
        {'entity': entity_key, 'analyser': analyser_id, 'keep': sorted(keep)},
    )
    return rows_affected(result)


async def write_details(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> int:
    """Upsert ``memory_details`` rows (the generator's columns; ``seen_at`` is never written here); the
    rows changed."""
    return await upsert_distinct(
        session, MemoryDetail, [{'project_id': project, **r} for r in rows], key=('entity_key',)
    )


_RENAME_SQL = text(
    'UPDATE entities e SET machine_name = w.name '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:names AS text[])) AS w(entity_key, name) '
    'WHERE e.entity_key = w.entity_key AND e.machine_name IS DISTINCT FROM w.name'
)


async def rename_machines(session: AsyncSession, names: Mapping[int, str]) -> None:
    """Make each name the generator's base title of its memory; a person's own title is a claim over it and
    stays."""
    if names:
        await session.execute(_RENAME_SQL, {'keys': list(names), 'names': list(names.values())})


@dataclass(frozen=True)
class MachineTitle:
    """The base title the generator gave a stored memory, and what it needs to be written again."""

    entity_key: int
    kind: str
    title_source: str
    period_start: dt.date
    title: str


# Statement T1: every stored memory of the project whose title is not a calendar entry's own, a page by key.
_MACHINE_TITLES_SQL = text(
    'SELECT d.entity_key, d.kind, d.title_source, d.period_start, e.machine_name AS title '
    'FROM memory_details d JOIN entities e ON e.entity_key = d.entity_key '
    'WHERE d.project_id = :project AND d.entity_key > :after '
    "AND d.title_source <> 'calendar' AND e.machine_name IS NOT NULL "
    'ORDER BY d.entity_key LIMIT :limit'
)


async def machine_titles(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[MachineTitle]:
    """The next ``limit`` stored memories after the key ``after`` with their base titles (statement T1)."""
    rows = await session.execute(
        _MACHINE_TITLES_SQL, {'project': project, 'after': after, 'limit': limit}
    )
    return [MachineTitle(**dict(r._mapping)) for r in rows]


_RETITLE_SQL = text(
    'UPDATE memory_chapters c SET title = w.new '
    'FROM unnest(CAST(:keys AS bigint[]), CAST(:old AS text[]), CAST(:new AS text[])) AS w(entity_key, old, new) '
    'WHERE c.entity_key = w.entity_key AND (c.title = w.old '
    'OR NOT EXISTS (SELECT 1 FROM memory_chapters o WHERE o.entity_key = c.entity_key AND o.idx <> c.idx))'
)


async def retitle_chapters(session: AsyncSession, titles: Mapping[int, tuple[str, str]]) -> None:
    """For each memory key with its ``(old, new)`` title: give ``new`` to the chapters titled ``old``, and to its
    only chapter whatever that says (a memory of one chapter titles it with its own title)."""
    if titles:
        await session.execute(
            _RETITLE_SQL,
            {
                'keys': list(titles),
                'old': [old for old, _new in titles.values()],
                'new': [new for _old, new in titles.values()],
            },
        )


async def replace_chapters(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Make the chapters of the memories exactly ``rows`` (``entity_key``, ``idx``, ``title``,
    ``caption``)."""
    await session.execute(
        delete(MemoryChapter).where(any_of(MemoryChapter.entity_key, entity_keys))
    )
    if rows:
        await session.execute(insert(MemoryChapter), [{'project_id': project, **r} for r in rows])


async def replace_members(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Make the member details of the memories exactly ``rows`` (``entity_key``, ``photo_key``,
    ``chapter_idx``, ``position``, ``role``, ``caption``, ``reasons``)."""
    await session.execute(delete(MemberDetail).where(any_of(MemberDetail.entity_key, entity_keys)))
    if rows:
        await session.execute(insert(MemberDetail), [{'project_id': project, **r} for r in rows])

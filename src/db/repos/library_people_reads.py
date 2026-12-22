"""The reads behind the library's people routes. Every function takes a session inside ``project_tx``;
a list is paged by a served keyset cursor, never by ``OFFSET``, and every statement names its index:

- the people list: ``ix_entity_state_list`` (``project_id``, ``kind``, ``member_count DESC``,
  ``entity_key``): a person's ``member_count`` is its photo count (ruling K4), so a person with no
  photo is ``member_count = 0`` and never listed; the sorts by name and by change read the project's
  persons through the same index prefix and keep the page in a top-N sort (a project has thousands of
  persons, not millions of rows);
- a person by its wire id: ``uq_entities_entity_id``, then the primary key of ``entity_state``; its
  merge chain: one primary-key lookup per hop;
- a person's faces: the partial ``ix_face_state_person_entity_key``, the faces by their primary key and
  the photos by theirs; the page is a top-N sort over the person's faces;
- the cover of a card: a face of the person on the cover photo (``ix_faces_photo_key``), else any face
  of the person (``ix_face_state_person_entity_key``);
- a face by its wire id: ``uq_faces_face_id``;
- the grouping status: the project's faces by ``ix_faces_project_key`` (``project_id`` is its first
  column, an index-only count), the faces a person holds by the project's ``face_state`` index, and the last
  finished grouping or assignment job by ``ix_jobs_project_recent``, one probe per kind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.config.advisory_locks import LIBRARY_PEOPLE_PINS
from src.db.queries.keyset import SortKey, SortSpec, keyset_clause, order_terms, sort_spec
from src.db.queries.totals import scalar_in_budget
from src.db.repos.person_faces import OWNING
from src.db.repos.video_face_tracks import UNHELD_FACES
from src.db.search_config import SEARCH_CONFIG
from src.domain.derived_keys import cache_key
from src.domain.fold_face import SUGGESTED as IN_REVIEW
from src.domain.list_totals import COUNT_BUDGET_MS, TOTAL_CAP, Total
from src.domain.wire_ids import dashed_ids_in


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MERGE_CHAIN_MAX = 64
PINNED_MAX = 50
"""The most people a library pins: the pinned block of the list is one read of at most this many."""
SUGGESTED = ('suggested',)
_REVIEW_FACE = f"fs.person_state = '{IN_REVIEW}'"
"""The faces in review, as the literal the partial index ``ix_face_state_review`` is written with."""
PEOPLE_SORTS: dict[str, SortSpec] = {
    'photos': sort_spec(
        'people_photos',
        [SortKey('e.member_count', 'bigint', 'desc')],
        tiebreak='e.entity_key',
        tiebreak_kind='bigint',
        opposite=True,
    ),
    'name': sort_spec(
        'people_name',
        [
            SortKey('(e.name_key IS NULL)', 'boolean', 'asc'),
            SortKey("COALESCE(e.name_key, '')", 'text', 'asc'),
        ],
        tiebreak='e.entity_key',
        tiebreak_kind='bigint',
    ),
    'recent': sort_spec(
        'people_recent',
        [SortKey('e.updated_at', 'timestamptz', 'desc')],
        tiebreak='e.entity_key',
        tiebreak_kind='bigint',
    ),
}
FACE_SORT = sort_spec(
    'person_faces', [], tiebreak='fs.face_key', tiebreak_kind='bigint', direction='asc'
)
SUGGESTION_SORT = sort_spec(
    'person_suggestions',
    [SortKey('COALESCE(fs.assign_score, 0)', 'real', 'desc')],
    tiebreak='fs.face_key',
    tiebreak_kind='bigint',
)

_STATES = bindparam('states', type_=ARRAY(Text()))
_CARD = (
    'e.entity_key, en.entity_id, e.name, e.hidden, e.member_count, e.revision, e.state, '
    'e.merged_into, COALESCE(cv.face_id, any_face.face_id) AS cover_face_id, '
    'CASE WHEN cv.face_id IS NOT NULL THEN cv.content_sha256 ELSE any_face.content_sha256 END '
    'AS cover_sha256, '
    'CASE WHEN cv.face_id IS NOT NULL THEN cv.imohash ELSE any_face.imohash END AS cover_imohash'
)
_COVER = """
LEFT JOIN LATERAL (
  SELECT f.face_id, ph.content_sha256, ph.imohash FROM faces f JOIN face_state fs ON fs.face_key = f.face_key
  JOIN photos ph ON ph.photo_key = f.photo_key
  WHERE f.photo_key = e.cover_photo_key AND fs.person_entity_key = e.entity_key
    AND fs.person_state = ANY(:states) ORDER BY f.face_key LIMIT 1
) cv ON TRUE
LEFT JOIN LATERAL (
  SELECT f.face_id, ph.content_sha256, ph.imohash FROM face_state fs JOIN faces f ON f.face_key = fs.face_key
  JOIN photos ph ON ph.photo_key = f.photo_key
  WHERE fs.person_entity_key = e.entity_key AND fs.person_state = ANY(:states) LIMIT 1
) any_face ON TRUE"""
# The live end of each merge chain: one primary-key lookup per hop (entity_state) for the whole set,
# bounded by the depth.
_CHAIN_ENDS = text(
    """WITH RECURSIVE chain(start_key, k, depth) AS (
  SELECT u.k, u.k, 0 FROM unnest(CAST(:keys AS bigint[])) AS u(k)
  UNION ALL
  SELECT c.start_key, s.merged_into, c.depth + 1 FROM chain c JOIN entity_state s ON s.entity_key = c.k
  WHERE s.merged_into IS NOT NULL AND c.depth < :max_depth
)
SELECT DISTINCT ON (start_key) start_key, k FROM chain ORDER BY start_key, depth DESC"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_PERSON_KEYS = text(
    'SELECT en.entity_id, en.entity_key FROM entities en WHERE en.project_id = :p '
    "AND en.entity_id = ANY(:ids) AND en.kind = 'person'"
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))
_PERSONS = text(
    f"""SELECT {_CARD}, (pd.pinned_at IS NOT NULL) AS pinned FROM entity_state e
JOIN entities en ON en.entity_key = e.entity_key
LEFT JOIN person_details pd ON pd.entity_key = e.entity_key {_COVER}
WHERE e.entity_key = ANY(:ks) AND e.project_id = :p AND e.kind = 'person'"""  # nosec B608  constant fragments; values are bound
).bindparams(_STATES, bindparam('ks', type_=ARRAY(BigInteger())))
_OWNED_FACE = text(
    'SELECT f.photo_key, ph.image_id FROM faces f JOIN face_state fs ON fs.face_key = f.face_key '
    'JOIN photos ph ON ph.photo_key = f.photo_key WHERE f.project_id = :p AND f.face_id = :id '
    'AND fs.person_entity_key = :k AND fs.person_state = ANY(:states)'
).bindparams(_STATES)
# Smart albums are what a person made by hand (tens per library): the project's rows are read through
# the prefix of uq_smart_albums_smart_album_id and filtered on the rule's text, as the erasure
# runner's rewrite does. A rule names a person by its wire id, unique, so its quoted text names nothing else.
_ALBUMS_NAMING = text(
    'SELECT count(*) FROM smart_albums WHERE project_id = :p AND rule::text LIKE ANY(:patterns)'
).bindparams(bindparam('patterns', type_=ARRAY(Text())))
# The faces of the library and the faces no person holds, each counted to :cap (the count stops at
# :cap rows, ix_faces_project_key with the project first; the unassigned ones through a left join on the
# face_state primary key), so a status read never walks a library's faces.
_FACES_TOTAL = text(
    'SELECT count(*) FROM (SELECT 1 FROM faces WHERE project_id = :p LIMIT :cap) AS bounded'
)
_FACES_UNASSIGNED = text(
    f'SELECT count(*) FROM (SELECT 1 FROM {UNHELD_FACES} LIMIT :cap) AS bounded'  # nosec B608  constant fragment
).bindparams(_STATES)
# The faces of the library and the photos that hold one, the numbers a purge of every face confirms, in one
# pass over the project's faces (``ix_faces_project_key``). The pass is a MATERIALIZED CTE: as a subquery,
# ``count(DISTINCT photo_key)`` let the planner walk ``ix_faces_photo_key`` in full for its order, every
# library's faces, rather than sort the project's (PostgreSQL 18 docs, "WITH Queries": MATERIALIZED computes
# the query once on its own; a join against the photos read every library's faces in sequence too). Exact,
# not capped: the person types the count back.
_FACES_HELD = text(
    'WITH held AS MATERIALIZED (SELECT photo_key FROM faces WHERE project_id = :p) '
    'SELECT count(*) AS faces, count(DISTINCT photo_key) AS photos FROM held'
)
_LAST_RUN = text(
    """SELECT max(finished_at) FROM (
  (SELECT finished_at FROM jobs WHERE project_id = :p AND kind = :group_kind AND status = 'completed'
   ORDER BY created_at DESC LIMIT 1)
  UNION ALL
  (SELECT finished_at FROM jobs WHERE project_id = :p AND kind = :assign_kind AND status = 'completed'
   ORDER BY created_at DESC LIMIT 1)
) t"""
)
_FACE_FOR_CROP = text(
    'SELECT f.face_key, f.bbox, ph.image_id, ph.width, ph.height, vf.still_key FROM faces f '
    'JOIN photos ph ON ph.photo_key = f.photo_key '
    'LEFT JOIN video_frames vf ON vf.video_frame_key = f.video_frame_key '
    'WHERE f.project_id = :p AND f.face_id = :id'
)
_FACE_CARD = 'fs.face_key, f.face_id, ph.image_id, ph.content_sha256, ph.imohash, fs.assign_score AS score, fs.person_state AS state, f.quality'


@dataclass(frozen=True)
class PersonRow:
    entity_key: int
    person_id: uuid.UUID
    name: str | None
    hidden: bool
    photo_count: int
    revision: int
    state: str
    cover_face_id: uuid.UUID | None
    cover_key: str | None
    """The content cache key of the cover face's photo (``c=`` of its url); ``None`` without a cover."""
    pinned: bool = False


@dataclass(frozen=True)
class FacesHeld:
    faces: int
    photos: int


@dataclass(frozen=True)
class FaceForCrop:
    face_key: int
    bbox: tuple[float, float, float, float]
    image_id: uuid.UUID
    width: int
    height: int
    still_key: str | None = None
    """The kept still of the frame a video's face was found in; ``None`` for a still's face, or a video face
    whose still was not kept."""


def person_row(m: Mapping[Any, Any]) -> PersonRow:
    """The :class:`PersonRow` of a row that selected the card columns."""
    return PersonRow(
        m['entity_key'], m['entity_id'], m['name'], m['hidden'], m['member_count'], m['revision'],
        m['state'], m['cover_face_id'],
        None if m['cover_face_id'] is None else cache_key(m['cover_sha256'], m['cover_imohash']),
        bool(m['pinned']),
    )  # fmt: skip


async def person_end_keys(
    session: AsyncSession, project: uuid.UUID, person_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, int | None]:
    """The ``entity_key`` at the live end of each person's merge chain, in two set reads; ``None``
    for an unknown id, a deleted person or one that is not a person (a forgotten person's row is
    deleted). A merged-away id answers the key of the person it was merged into."""
    wanted = sorted(set(person_ids))
    if not wanted:
        return {}
    keys = {
        r.entity_id: r.entity_key
        for r in await session.execute(_PERSON_KEYS, {'p': project, 'ids': wanted})
    }
    if not keys:
        return dict.fromkeys(wanted)
    ends = {
        r.start_key: r.k
        for r in await session.execute(
            _CHAIN_ENDS, {'keys': sorted(keys.values()), 'max_depth': MERGE_CHAIN_MAX}
        )
    }
    return {i: ends[keys[i]] if i in keys else None for i in wanted}


# The documents a person saved that may name people by wire id: a saved smart album or search
# (ix_smart_albums_state; a suggested or dismissed one is not the person's), a print document's source
# (ix_print_documents_recent) and an automation rule at its current revision
# (uq_config_documents_project_id_kind_name, the revision by primary key).
_SAVED_DOCUMENTS = text(
    "SELECT CAST(rule AS text) AS body FROM smart_albums WHERE project_id = :p AND state = 'saved' "
    'UNION ALL SELECT CAST(source_body AS text) FROM print_documents WHERE project_id = :p '
    'UNION ALL SELECT CAST(r.body AS text) FROM config_documents d '
    'JOIN config_revisions r ON r.config_id = d.id AND r.revision = d.current_revision '
    "WHERE d.project_id = :p AND d.kind = 'library_automation'"
)


async def persons_named_by_documents(session: AsyncSession, project: uuid.UUID) -> set[int]:
    """The persons (their live chain ends) a saved smart album or search, a print document or an
    automation rule names. A document holds the wire id in a rule condition, a filter term or a rule
    kept as text, so every id written in it is read and those that are no person are dropped."""
    named: set[uuid.UUID] = set()
    for row in await session.execute(_SAVED_DOCUMENTS, {'p': project}):
        named |= dashed_ids_in(row.body)
    ends = await person_end_keys(session, project, list(named))
    return {key for key in ends.values() if key is not None}


async def live_persons(
    session: AsyncSession, project: uuid.UUID, person_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, PersonRow | None]:
    """Each person id followed along its merges to the live end, in three set reads; ``None`` for an
    unknown id, a deleted person or one that is not a person (a forgotten person's row is deleted)."""
    ends = await person_end_keys(session, project, person_ids)
    live = sorted({k for k in ends.values() if k is not None})
    cards = {}
    if live:
        cards = {
            m['entity_key']: person_row(m)
            for m in (
                r._mapping
                for r in await session.execute(
                    _PERSONS, {'ks': live, 'p': project, 'states': list(OWNING)}
                )
            )
        }
    return {i: None if k is None else cards.get(k) for i, k in ends.items()}


async def persons_of_keys(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, PersonRow]:
    """Each person key followed along its merges to the live person, in two set reads; a key with
    no live person is left out."""
    if not keys:
        return {}
    ends = {
        r.start_key: r.k
        for r in await session.execute(
            _CHAIN_ENDS, {'keys': sorted(set(keys)), 'max_depth': MERGE_CHAIN_MAX}
        )
    }
    cards = {
        m['entity_key']: person_row(m)
        for m in (
            r._mapping
            for r in await session.execute(
                _PERSONS,
                {'ks': sorted(set(ends.values())), 'p': project, 'states': list(OWNING)},
            )
        )
    }
    return {start: cards[end] for start, end in ends.items() if end in cards}


async def owned_face_photo(
    session: AsyncSession, project: uuid.UUID, person_key: int, face_id: uuid.UUID
) -> tuple[int, uuid.UUID] | None:
    """The photo key and wire id of a face the person owns (``uq_faces_face_id``), else ``None``."""
    row = (
        await session.execute(
            _OWNED_FACE, {'p': project, 'id': face_id, 'k': person_key, 'states': list(OWNING)}
        )
    ).first()
    return None if row is None else (row.photo_key, row.image_id)


@dataclass(frozen=True)
class PeopleView:
    """What an exclusion rule takes out of the people list: the persons a hide rule names
    (``exclude_keys``), and every person with no photo the view keeps (``where``, conjuncts over
    ``photo_state s`` with their bound ``params``), as an album with none is left out."""

    exclude_keys: Sequence[int] = ()
    where: Sequence[str] = ()
    params: Mapping[str, Any] = field(default_factory=dict)

    def binds(self) -> dict[str, Any]:
        return {**self.params, 'exclude': sorted(self.exclude_keys)}


NO_VIEW = PeopleView()


def _people_where(
    *, include_hidden: bool, named: bool | None, view: PeopleView = NO_VIEW, titled: bool = False
) -> str:
    parts = [
        "e.project_id = :p AND e.kind = 'person' AND e.merged_into IS NULL AND e.member_count > 0"
    ]
    if not include_hidden:
        parts.append('NOT e.hidden')
    if named is not None:
        parts.append('e.name IS NOT NULL' if named else 'e.name IS NULL')
    if titled:
        # the name against ``:title_q`` (src.domain.title_words.title_prefix_query), a filter on the
        # rows of the listing index: ix_entity_state_words holds the collections, not the persons
        parts.append(
            f"to_tsvector('{SEARCH_CONFIG}', coalesce(e.name, '')) "
            f"@@ to_tsquery('{SEARCH_CONFIG}', :title_q)"
        )
    if view.exclude_keys:
        parts.append('e.entity_key <> ALL(CAST(:exclude AS bigint[]))')
    if view.where:
        kept = ' AND '.join(view.where)
        parts.append(
            'EXISTS (SELECT 1 FROM face_state vfs JOIN faces vf ON vf.face_key = vfs.face_key '  # nosec B608  constant fragments; values are bound
            'JOIN photo_state s ON s.photo_key = vf.photo_key '
            'WHERE vfs.person_entity_key = e.entity_key '
            'AND vfs.person_state = ANY(CAST(:states AS text[])) '
            f'AND {kept})'
        )
    return ' AND '.join(parts)


def people_total_statement(
    *, include_hidden: bool, named: bool | None, view: PeopleView = NO_VIEW, titled: bool = False
) -> Any:
    """The capped count of the listed persons ``view`` leaves in (``ix_entity_state_list``)."""
    where = _people_where(include_hidden=include_hidden, named=named, view=view, titled=titled)
    return text(
        f'SELECT count(*) FROM (SELECT 1 FROM entity_state e WHERE {where} LIMIT :cap) c'  # nosec B608  constant fragments; values are bound
    )


async def people_total(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    include_hidden: bool,
    named: bool | None,
    view: PeopleView = NO_VIEW,
    title_q: str | None = None,
) -> Total:
    """The listed persons ``view`` leaves in, counted to the cap inside the budget."""
    statement = people_total_statement(
        include_hidden=include_hidden, named=named, view=view, titled=title_q is not None
    )
    counted = await scalar_in_budget(
        session,
        statement,
        {
            **view.binds(),
            'p': project,
            'cap': TOTAL_CAP + 1,
            'states': list(OWNING),
            'title_q': title_q,
        },
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)


def people_page_statement(
    sort: SortSpec,
    *,
    include_hidden: bool,
    named: bool | None,
    keyset_sql: str,
    view: PeopleView = NO_VIEW,
    titled: bool = False,
) -> Any:
    """The statement of one people page; ``keyset_sql`` is the cursor's WHERE (empty: first page);
    ``view`` takes out what an exclusion rule hides, ``titled`` keeps the names ``:title_q`` matches."""
    where = _people_where(include_hidden=include_hidden, named=named, view=view, titled=titled)
    return text(
        f'SELECT {_CARD}, FALSE AS pinned, {sort.select_list()} FROM entity_state e '  # nosec B608  constant fragments; values are bound
        f'JOIN entities en ON en.entity_key = e.entity_key {_COVER} '
        f'WHERE {where}{" AND " + keyset_sql if keyset_sql else ""} '
        f'ORDER BY {order_terms(sort)} LIMIT :limit'
    ).bindparams(_STATES)


_LOCK_PINS = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_PEOPLE_PINS}, hashtext(CAST(:p AS text)))'  # nosec B608  an int constant
)


async def lock_pins(session: AsyncSession, project: uuid.UUID) -> None:
    """Hold the project's pin lock to the end of the transaction: the count of pinned people and the
    pin's claim that follows are one step (a short write section, as the calendar albums' cap)."""
    await session.execute(_LOCK_PINS, {'p': project})


def pinned_people_statement(
    *, include_hidden: bool, named: bool | None, view: PeopleView = NO_VIEW, titled: bool = False
) -> Any:
    """PP1: the pinned people the list shows, in the order they were pinned (``pinned_at``, then the
    key), at most :data:`PINNED_MAX`. The where-clause is the page's own, so a person the filter or a
    hide rule leaves out is not shown because it is pinned. ``ix_person_details_pinned`` (the project's
    pinned people in order), then each person by ``pk_entity_state``."""
    where = _people_where(include_hidden=include_hidden, named=named, view=view, titled=titled)
    return text(
        f'SELECT {_CARD}, TRUE AS pinned FROM person_details pd '  # nosec B608  constant fragments; values are bound
        'JOIN entity_state e ON e.entity_key = pd.entity_key '
        f'JOIN entities en ON en.entity_key = e.entity_key {_COVER} '
        f'WHERE pd.project_id = :p AND pd.pinned_at IS NOT NULL AND {where} '
        'ORDER BY pd.pinned_at, e.entity_key LIMIT :pinned_max'
    ).bindparams(_STATES)


async def pinned_people(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    include_hidden: bool,
    named: bool | None,
    view: PeopleView = NO_VIEW,
    title_q: str | None = None,
) -> list[dict[str, Any]]:
    """The pinned people (see :func:`pinned_people_statement`) as person cards."""
    statement = pinned_people_statement(
        include_hidden=include_hidden, named=named, view=view, titled=title_q is not None
    )
    rows = await session.execute(
        statement,
        {
            **view.binds(),
            'p': project,
            'states': list(OWNING),
            'pinned_max': PINNED_MAX,
            'title_q': title_q,
        },
    )
    return [dict(r._mapping) for r in rows]


async def people_page(
    session: AsyncSession,
    project: uuid.UUID,
    sort: SortSpec,
    *,
    include_hidden: bool,
    named: bool | None,
    after: Sequence[Any] | None,
    limit: int,
    view: PeopleView = NO_VIEW,
    title_q: str | None = None,
) -> list[dict[str, Any]]:
    """Up to ``limit`` person cards after the cursor, with the keys a cursor is made of; what
    ``view`` hides is left out."""
    clause = keyset_clause(sort, after)
    statement = people_page_statement(
        sort,
        include_hidden=include_hidden,
        named=named,
        keyset_sql=clause.sql,
        view=view,
        titled=title_q is not None,
    )
    rows = await session.execute(
        statement,
        {
            **view.binds(),
            'p': project,
            'limit': limit,
            'states': list(OWNING),
            'title_q': title_q,
            **clause.params,
        },
    )
    return [dict(r._mapping) for r in rows]


_PHOTO_COUNTS = (
    'SELECT fs.person_entity_key AS k, count(DISTINCT f.photo_key) AS n FROM face_state fs '
    'JOIN faces f ON f.face_key = fs.face_key JOIN photo_state s ON s.photo_key = f.photo_key '
    'WHERE fs.person_entity_key = ANY(CAST(:persons AS bigint[])) AND fs.person_state = ANY(:states)'
)


async def visible_photo_counts(
    session: AsyncSession,
    person_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[int, int]:
    """Each person's photo count over the photos ``where`` keeps (conjuncts over ``photo_state s``):
    ``member_count``'s rule (distinct photos of the faces the person holds) under the view of a hide
    rule; one grouped read over ``ix_face_state_person_entity_key``. A person with none is absent."""
    if not person_keys:
        return {}
    tests = ''.join(f' AND {w}' for w in where)
    statement = text(f'{_PHOTO_COUNTS}{tests} GROUP BY 1').bindparams(_STATES)  # nosec B608  constant fragments; values are bound
    rows = await session.execute(
        statement, {**params, 'persons': sorted(set(person_keys)), 'states': list(OWNING)}
    )
    return {int(r.k): int(r.n) for r in rows}


ONLY_IN_LOCKED_SQL = text(
    'SELECT EXISTS (SELECT 1 FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
    'JOIN photo_state s ON s.photo_key = f.photo_key '
    'WHERE fs.person_entity_key = :k AND fs.person_state = ANY(:states) AND s.locked) '
    'AND NOT EXISTS (SELECT 1 FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
    'JOIN photo_state s ON s.photo_key = f.photo_key '
    'WHERE fs.person_entity_key = :k AND fs.person_state = ANY(:states) AND NOT s.locked)'
).bindparams(_STATES)


async def only_in_locked_photos(session: AsyncSession, person_key: int) -> bool:
    """Whether the person holds a face in the locked folder and on no photo outside it: such a person is
    not found by id outside an open folder (``ix_face_state_person_entity_key``, each face's photo by its
    primary key)."""
    found = await session.execute(ONLY_IN_LOCKED_SQL, {'k': person_key, 'states': list(OWNING)})
    return bool(found.scalar_one())


def face_counts_statement(view: Sequence[str] = ()) -> Any:
    """The person's faces by ``face_state.person_state`` on the photos ``view`` keeps
    (``ix_face_state_person_entity_key``, then each face's photo by its primary key)."""
    return text(
        'SELECT fs.person_state, count(*) AS n FROM face_state fs '  # nosec B608  constant fragments; values are bound
        f'WHERE fs.project_id = :p AND fs.person_entity_key = :k{on_kept_photo(view)} '
        'GROUP BY fs.person_state'
    )


async def face_counts(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """The person's faces by ``face_state.person_state``, on the photos ``view`` keeps."""
    rows = await session.execute(
        face_counts_statement(view), {**(view_params or {}), 'p': project, 'k': person_key}
    )
    return {r.person_state: int(r.n) for r in rows}


def on_kept_photo(view: Sequence[str]) -> str:
    """`` AND`` the face's photo passes ``view`` (conjuncts over ``photo_state s``; empty: no test),
    the photo by its primary key."""
    if not view:
        return ''
    tests = ' AND '.join(view)
    return (
        ' AND EXISTS (SELECT 1 FROM faces vf JOIN photo_state s ON s.photo_key = vf.photo_key '  # nosec B608  constant fragments; values are bound
        f'WHERE vf.face_key = fs.face_key AND {tests})'
    )


def faces_page_statement(sort: SortSpec, *, keyset_sql: str, view: Sequence[str] = ()) -> Any:
    """The statement of one page of a person's faces; ``keyset_sql`` is the cursor's WHERE and
    ``view`` the conjuncts the face's photo must pass."""
    base = 'fs.project_id = :p AND fs.person_entity_key = :k AND fs.person_state = ANY(:states)'
    where = f'{base} AND {keyset_sql}' if keyset_sql else base
    return text(
        f'SELECT {_FACE_CARD}, {sort.select_list()} FROM face_state fs '  # nosec B608  constant fragments; values are bound
        'JOIN faces f ON f.face_key = fs.face_key JOIN photos ph ON ph.photo_key = f.photo_key '
        f'WHERE {where}{on_kept_photo(view)} ORDER BY {order_terms(sort)} LIMIT :limit'
    ).bindparams(_STATES)


async def faces_page(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    sort: SortSpec,
    *,
    states: Sequence[str],
    after: Sequence[Any] | None,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Up to ``limit`` of the person's faces in ``states`` on the photos ``view`` keeps, in the order
    of ``sort``."""
    clause = keyset_clause(sort, after)
    rows = await session.execute(
        faces_page_statement(sort, keyset_sql=clause.sql, view=view),
        {
            **(view_params or {}),
            'p': project,
            'k': person_key,
            'states': list(states),
            'limit': limit,
            **clause.params,
        },
    )
    return [dict(r._mapping) for r in rows]


def face_keys_statement(view: Sequence[str] = ()) -> Any:
    """The keys of the person's faces in ``:states`` on the photos ``view`` keeps, at most ``:limit``
    (``ix_face_state_person_entity_key``, then each face's photo by its primary key): the faces of a
    bulk act that names a whole list instead of ids."""
    return text(
        'SELECT fs.face_key FROM face_state fs WHERE fs.project_id = :p '  # nosec B608  constant fragments; values are bound
        f'AND fs.person_entity_key = :k AND fs.person_state = ANY(:states){on_kept_photo(view)} '
        'ORDER BY fs.face_key LIMIT :limit'
    ).bindparams(_STATES)


async def face_keys(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    states: Sequence[str],
    *,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[int]:
    """Up to ``limit`` keys of the person's faces in ``states`` on the photos ``view`` keeps, by key."""
    rows = await session.execute(
        face_keys_statement(view),
        {
            **(view_params or {}),
            'p': project,
            'k': person_key,
            'states': list(states),
            'limit': limit,
        },
    )
    return [int(r.face_key) for r in rows]


async def faces_total(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    states: Sequence[str],
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> Total:
    """The person's faces in ``states`` on the photos ``view`` keeps, counted to the cap inside the
    budget."""
    statement = text(
        'SELECT count(*) FROM (SELECT 1 FROM face_state fs WHERE fs.project_id = :p '  # nosec B608  constant fragments; values are bound
        f'AND fs.person_entity_key = :k AND fs.person_state = ANY(:states){on_kept_photo(view)} '
        'LIMIT :cap) c'
    ).bindparams(_STATES)
    counted = await scalar_in_budget(
        session,
        statement,
        {
            **(view_params or {}),
            'p': project,
            'k': person_key,
            'states': list(states),
            'cap': TOTAL_CAP + 1,
        },
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)


async def face_for_crop(
    session: AsyncSession, project: uuid.UUID, face_id: uuid.UUID
) -> FaceForCrop | None:
    """The box and photo of a face of the project (``uq_faces_face_id``), or ``None``."""
    row = (await session.execute(_FACE_FOR_CROP, {'p': project, 'id': face_id})).first()
    if row is None:
        return None
    x1, y1, x2, y2 = (float(v) for v in row.bbox)
    return FaceForCrop(
        row.face_key, (x1, y1, x2, y2), row.image_id, row.width, row.height, row.still_key
    )


async def unassigned_faces(session: AsyncSession, project: uuid.UUID) -> Total:
    """The faces no person holds (a face is held when ``assigned`` or ``confirmed``), counted to
    :data:`TOTAL_CAP` inside :data:`COUNT_BUDGET_MS`; ``unknown`` when it ran over (a library whose
    faces almost all have a person has few to find among many)."""
    unassigned = await scalar_in_budget(
        session,
        _FACES_UNASSIGNED,
        {'p': project, 'states': list(OWNING), 'cap': TOTAL_CAP + 1},
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if unassigned is None else Total.of_count(int(unassigned), TOTAL_CAP)


async def faces_counts(session: AsyncSession, project: uuid.UUID) -> tuple[Total, Total]:
    """``(faces, faces no person holds)`` of the project, each counted to :data:`TOTAL_CAP` (``capped``
    says more); see :func:`unassigned_faces` for the second."""
    total = (await session.execute(_FACES_TOTAL, {'p': project, 'cap': TOTAL_CAP + 1})).scalar_one()
    return Total.of_count(int(total), TOTAL_CAP), await unassigned_faces(session, project)


async def faces_held(session: AsyncSession, project: uuid.UUID) -> FacesHeld:
    """How many faces the library holds and how many photos hold them (see ``_FACES_HELD``)."""
    row = (await session.execute(_FACES_HELD, {'p': project})).one()
    return FacesHeld(int(row.faces), int(row.photos))


def review_faces_statement(view: PeopleView = NO_VIEW) -> Any:
    """The faces in the review band (``suggested``) of the people the list shows: a face counts when
    its person passes the people list's own where-clause (listed, not hidden, not left out by a
    rule) and its photo passes ``view``'s photo conjuncts. ``ix_face_state_project_id``, then the
    person by ``pk_entity_state`` and the photo by its primary key."""
    listed = _people_where(include_hidden=False, named=None, view=view)
    return text(
        'SELECT count(*) FROM (SELECT 1 FROM face_state fs WHERE fs.project_id = :p '  # nosec B608  constant fragments; values are bound
        f'AND {_REVIEW_FACE} AND EXISTS (SELECT 1 FROM entity_state e '
        f'WHERE e.entity_key = fs.person_entity_key AND {listed}){on_kept_photo(view.where)} '
        'LIMIT :cap) c'
    )


def review_person_statement(view: PeopleView = NO_VIEW) -> Any:
    """The wire id of the first listed person that holds a face in the review band, in the order of
    the people list (``ix_entity_state_list`` walked in order, one ``ix_face_state_person_entity_key``
    probe per person until one matches); ``NULL`` when none does."""
    listed = _people_where(include_hidden=False, named=None, view=view)
    return text(
        'SELECT (SELECT en.entity_id FROM entity_state e JOIN entities en ON en.entity_key = e.entity_key '  # nosec B608  constant fragments; values are bound
        f'WHERE {listed} AND EXISTS (SELECT 1 FROM face_state fs WHERE fs.project_id = :p '
        f'AND fs.person_entity_key = e.entity_key AND {_REVIEW_FACE}'
        f'{on_kept_photo(view.where)}) ORDER BY e.member_count DESC, e.entity_key LIMIT 1)'
    )


async def review_person(
    session: AsyncSession, project: uuid.UUID, view: PeopleView = NO_VIEW
) -> uuid.UUID | None:
    """The first person of the people list with faces to review (see :func:`review_person_statement`),
    inside :data:`COUNT_BUDGET_MS`; ``None`` when there is none or the read ran over."""
    found: uuid.UUID | None = await scalar_in_budget(
        session,
        review_person_statement(view),
        {**view.binds(), 'p': project, 'states': list(OWNING)},
        COUNT_BUDGET_MS,
    )
    return found


async def review_faces(
    session: AsyncSession, project: uuid.UUID, view: PeopleView = NO_VIEW
) -> Total:
    """The faces waiting for a yes or a no, counted to :data:`TOTAL_CAP` inside
    :data:`COUNT_BUDGET_MS` (the sum of the ``suggested_count`` of the listed people)."""
    counted = await scalar_in_budget(
        session,
        review_faces_statement(view),
        {
            **view.binds(),
            'p': project,
            'states': list(OWNING),
            'cap': TOTAL_CAP + 1,
        },
        COUNT_BUDGET_MS,
    )
    return Total.not_counted() if counted is None else Total.of_count(int(counted), TOTAL_CAP)


async def last_grouping_finish(
    session: AsyncSession, project: uuid.UUID, group_kind: str, assign_kind: str
) -> dt.datetime | None:
    """When the latest completed job of either kind finished, or ``None`` when none has."""
    row = await session.execute(
        _LAST_RUN, {'p': project, 'group_kind': group_kind, 'assign_kind': assign_kind}
    )
    finished: dt.datetime | None = row.scalar_one()
    return finished


async def albums_naming_people(
    session: AsyncSession, project: uuid.UUID, person_ids: Sequence[uuid.UUID]
) -> int:
    """The smart albums whose rule names one of the people (forgetting them rewrites those rules)."""
    if not person_ids:
        return 0
    patterns = [f'%"{i}"%' for i in person_ids]
    return int(
        (await session.execute(_ALBUMS_NAMING, {'p': project, 'patterns': patterns})).scalar_one()
    )

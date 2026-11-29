"""The vocabulary reads of the understood sentence: whole names of the library, by set.

One statement per kind answers every candidate of a sentence at once (``= ANY(:names)`` over the
folded runs of the sentence, never one statement per candidate). A name is folded in SQL as the
parser folds a word: accents taken off (``unaccent``), lower case, every run of characters that is no
letter or digit one space. SQL is the only fold: :func:`candidate_keys` gives each candidate of the
sentence its key, every statement returns the keys of its rows, and the service meets the two by key
(PostgreSQL 18, "unaccent": https://www.postgresql.org/docs/18/unaccent.html). The view rule is the suggestions' (:mod:`src.db.repos.library_search_reads`):
a person a hide rule names, and a place, album or keyword no photo in view holds, is never read.

* U1 people: the named, visible people with a photo, through ``ix_entity_state_list``.
* U2 towns and U3 first-level regions: the library's distinct towns from ``photo_places``
  (``ix_photo_places_filter``) to ``geo_places`` by its primary key, never a scan of ``geo_places``.
* U4 the library's distinct (make, model) pairs by a loose index scan over ``ix_photo_capture_camera``
  (a recursive common table expression; PostgreSQL wiki, "Loose indexscan"); U4b which of the pairs the
  sentence named have a photo in view.
* U5 albums and keywords through ``ix_entity_state_list``; U6 classes through the project's class table.
* H1 the latitude of a home town (primary key of ``geo_places``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import ARRAY, Text, bindparam, text

from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos import library_search_reads as reads
from src.db.repos.person_faces import OWNING


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

NAME_LIMIT = 40
"""The most rows one kind returns for one sentence (a sentence names few things)."""
CAMERA_PAIR_LIMIT = 2_000
"""The most (make, model) pairs read: a library holds a few hundred."""
CAMERA_CHECK_LIMIT = 400


def _folded(column: str) -> str:
    """``column`` as the parser folds a word (accents off, lower case, one space between words)."""
    return f"btrim(regexp_replace(lower(public.unaccent({column})), '[^[:alnum:]]+', ' ', 'g'))"


class Named(NamedTuple):
    """A person, album, keyword or class: its public id (or name), its name, its photo count and the
    SQL keys its name answers to (a keyword: its whole path and its last word)."""

    ident: Any
    name: str
    photos: int
    keys: tuple[str, ...]


class Town(NamedTuple):
    geonames_id: int
    name: str
    ascii_name: str
    country: str
    admin1_code: str | None
    admin1_name: str | None
    photos: int
    keys: tuple[str, ...]


class Region(NamedTuple):
    country: str
    admin1_code: str
    name: str
    photos: int
    keys: tuple[str, ...]


_PEOPLE = (
    f'SELECT e.entity_id, es.name, es.member_count, {_folded("es.name")} FROM entity_state es '  # nosec B608  constant fragments; values are bound
    'JOIN entities e ON e.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'person' AND es.merged_into IS NULL "
    f'AND NOT es.hidden AND es.member_count > 0 AND {_folded("es.name")} = ANY(CAST(:names AS text[])) '
    'AND es.entity_key <> ALL(CAST(:exclude AS bigint[])){kept} '
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
_ALBUMS = (
    f'SELECT e.entity_id, es.name, es.member_count, {_folded("es.name")} FROM entity_state es '  # nosec B608  constant fragments; values are bound
    'JOIN entities e ON e.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'album' AND es.merged_into IS NULL "
    f"AND es.state = 'active' AND {_folded('es.name')} = ANY(CAST(:names AS text[])){{kept}} "
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
_KEYWORD_LEAF = _folded(r"substring(es.path from '[^/]*$')")
# a keyword is typed as its whole path or as its last word ("beach" for "nature/beach")
_KEYWORDS = (
    f'SELECT es.path, es.path, es.member_count, {_folded("es.path")}, {_KEYWORD_LEAF} '  # nosec B608  constant fragments; values are bound
    'FROM entity_state es '
    "WHERE es.project_id = :project AND es.kind = 'keyword' AND es.merged_into IS NULL "
    f"AND NOT es.hidden AND es.state = 'active' AND ({_folded('es.path')} = ANY(CAST(:names AS text[])) "
    f'OR {_KEYWORD_LEAF} = ANY(CAST(:names AS text[]))){{kept}} '
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
_CLASSES = text(
    f'SELECT pc.name, {_folded("pc.name")} FROM project_classes pc WHERE pc.project_id = :project AND NOT pc.deprecated '  # nosec B608  constant fragments; values are bound
    f'AND pc.merged_into IS NULL AND {_folded("pc.name")} = ANY(CAST(:names AS text[])) '
    'AND pc.name <> ALL(CAST(:hidden AS text[])) ORDER BY pc.name LIMIT :n'
).bindparams(bindparam('names', type_=ARRAY(Text())), bindparam('hidden', type_=ARRAY(Text())))
# the project's towns with a photo, each once, then their rows of geo_places by primary key
_HELD_TOWNS = (
    'WITH held AS (SELECT pp.geonames_id, count(*) AS n FROM photo_places pp '
    'WHERE pp.project_id = :project AND pp.geonames_id IS NOT NULL{kept} GROUP BY pp.geonames_id) '
)
_TOWNS = (
    _HELD_TOWNS
    + f'SELECT g.geonames_id, g.name, g.ascii_name, g.country_code, g.admin1_code, g.admin1_name, held.n, '  # nosec B608  constant fragments; values are bound
    f'{_folded("g.name")}, {_folded("g.ascii_name")} '
    'FROM held JOIN geo_places g ON g.geonames_id = held.geonames_id '
    f'WHERE {_folded("g.name")} = ANY(CAST(:names AS text[])) '
    f'OR {_folded("g.ascii_name")} = ANY(CAST(:names AS text[])) '
    'ORDER BY held.n DESC, g.geonames_id LIMIT :n'
)
_REGIONS = (
    _HELD_TOWNS + f'SELECT g.country_code, g.admin1_code, g.admin1_name, sum(held.n) AS photos, '  # nosec B608  constant fragments; values are bound
    f'{_folded("g.admin1_name")} '
    'FROM held JOIN geo_places g ON g.geonames_id = held.geonames_id '
    f'WHERE g.admin1_code IS NOT NULL AND {_folded("g.admin1_name")} = ANY(CAST(:names AS text[])) '
    'GROUP BY g.country_code, g.admin1_code, g.admin1_name ORDER BY photos DESC, g.country_code, '
    'g.admin1_code LIMIT :n'
)
# A row comparison with a NULL make is unknown, so the pairs of a camera that wrote no make are
# walked apart (by model, make IS NULL).
_CAMERA_PAIRS = text(
    'WITH RECURSIVE made AS ('
    '(SELECT camera_make, camera_model FROM photo_capture WHERE project_id = :project '
    'AND camera_make IS NOT NULL AND camera_model IS NOT NULL ORDER BY camera_make, camera_model LIMIT 1) '
    'UNION ALL '
    'SELECT n.camera_make, n.camera_model FROM made, LATERAL ('
    'SELECT camera_make, camera_model FROM photo_capture WHERE project_id = :project '
    'AND camera_make IS NOT NULL AND camera_model IS NOT NULL '
    'AND (camera_make, camera_model) > (made.camera_make, made.camera_model) '
    'ORDER BY camera_make, camera_model LIMIT 1) n), '
    'unmade AS ('
    '(SELECT camera_make, camera_model FROM photo_capture WHERE project_id = :project '
    'AND camera_make IS NULL AND camera_model IS NOT NULL ORDER BY camera_model LIMIT 1) '
    'UNION ALL '
    'SELECT n.camera_make, n.camera_model FROM unmade, LATERAL ('
    'SELECT camera_make, camera_model FROM photo_capture WHERE project_id = :project '
    'AND camera_make IS NULL AND camera_model > unmade.camera_model '
    'ORDER BY camera_model LIMIT 1) n) '
    'SELECT camera_make, camera_model FROM made UNION ALL '
    'SELECT camera_make, camera_model FROM unmade LIMIT :cap'
)
_CAMERAS_IN_VIEW = (
    'SELECT c.make, c.model FROM unnest(CAST(:makes AS text[]), CAST(:models AS text[])) '
    'AS c(make, model) WHERE EXISTS (SELECT 1 FROM photo_capture pc '
    'JOIN photo_state s ON s.photo_key = pc.photo_key WHERE pc.project_id = :project '
    'AND pc.camera_make = c.make AND pc.camera_model = c.model AND {seen}) '
    "OR (c.make = '' AND EXISTS (SELECT 1 FROM photo_capture pc "
    'JOIN photo_state s ON s.photo_key = pc.photo_key WHERE pc.project_id = :project '
    'AND pc.camera_make IS NULL AND pc.camera_model = c.model AND {seen}))'
)
# every candidate of the sentence with the key the statements compare: the fold is SQL's alone
_CANDIDATE_KEYS = text(f'SELECT t.x, {_folded("t.x")} FROM unnest(CAST(:names AS text[])) AS t(x)')  # nosec B608  constant fragments; values are bound
_HOME_LATITUDE = text('SELECT g.lat FROM geo_places g WHERE g.geonames_id = :id')


def people_sql(view: Sequence[str]) -> str:
    """U1 under the view conjuncts ``view`` (none while no rule hides)."""
    return reads.kept_sql(_PEOPLE, reads.PERSON_IN_VIEW, view)


def albums_sql(view: Sequence[str]) -> str:
    """U5, albums."""
    return reads.kept_sql(_ALBUMS, reads.ALBUM_IN_VIEW, view)


def keywords_sql(view: Sequence[str]) -> str:
    """U5, keywords."""
    return reads.kept_sql(_KEYWORDS, reads.ALBUM_IN_VIEW, view)


def towns_sql(view: Sequence[str]) -> str:
    """U2."""
    return reads.kept_sql(_TOWNS, reads.PLACE_IN_VIEW, view)


def regions_sql(view: Sequence[str]) -> str:
    """U3."""
    return reads.kept_sql(_REGIONS, reads.PLACE_IN_VIEW, view)


def cameras_in_view_sql(view: Sequence[str]) -> str:
    """U4b under the view conjuncts."""
    seen = ' AND '.join([visibility_clause('default'), *view])
    return _CAMERAS_IN_VIEW.format(seen=seen)


async def _rows(
    session: AsyncSession, statement: str, view: reads.SuggestView, binds: dict[str, Any]
) -> Sequence[Any]:
    return await reads.named_rows(session, statement, view, {**binds, 'n': NAME_LIMIT})


async def people(
    session: AsyncSession, project: uuid.UUID, names: Sequence[str], view: reads.SuggestView
) -> list[Named]:
    """U1: the named, visible people with a photo whose folded name is in ``names``, most photos
    first; never a person a hide rule names or with no photo in view."""
    statement = people_sql(view.where)
    binds = {
        'project': project,
        'names': list(names),
        'exclude': sorted(view.exclude_keys),
        'owning': list(OWNING),
    }
    return [
        Named(r[0], str(r[1]), int(r[2]), (str(r[3]),))
        for r in await _rows(session, statement, view, binds)
    ]


async def albums(
    session: AsyncSession, project: uuid.UUID, names: Sequence[str], view: reads.SuggestView
) -> list[Named]:
    """U5: the albums whose folded title is in ``names`` and that hold a photo in view."""
    statement = albums_sql(view.where)
    binds = {'project': project, 'names': list(names)}
    return [
        Named(r[0], str(r[1]), int(r[2]), (str(r[3]),))
        for r in await _rows(session, statement, view, binds)
    ]


async def keywords(
    session: AsyncSession, project: uuid.UUID, names: Sequence[str], view: reads.SuggestView
) -> list[Named]:
    """U5: the keyword paths whose folded path, or last word, is in ``names``."""
    statement = keywords_sql(view.where)
    binds = {'project': project, 'names': list(names)}
    return [
        Named(str(r[0]), str(r[1]), int(r[2]), (str(r[3]), str(r[4])))
        for r in await _rows(session, statement, view, binds)
    ]


async def classes(
    session: AsyncSession, project: uuid.UUID, names: Sequence[str], hidden: Sequence[str]
) -> list[Named]:
    """U6: the class names whose folded name is in ``names``, but those a hide rule names."""
    rows = await session.execute(
        _CLASSES,
        {'project': project, 'names': list(names), 'hidden': list(hidden), 'n': NAME_LIMIT},
    )
    return [Named(str(r[0]), str(r[0]), 0, (str(r[1]),)) for r in rows]


async def towns(
    session: AsyncSession, project: uuid.UUID, names: Sequence[str], view: reads.SuggestView
) -> list[Town]:
    """U2: the towns the library holds whose name or ascii name is folded into ``names``, most
    photos first."""
    statement = towns_sql(view.where)
    rows = await _rows(session, statement, view, {'project': project, 'names': list(names)})
    return [
        Town(
            int(r[0]),
            str(r[1]),
            str(r[2]),
            str(r[3]),
            r[4],
            r[5],
            int(r[6]),
            (str(r[7]), str(r[8])),
        )
        for r in rows
    ]


async def regions(
    session: AsyncSession, project: uuid.UUID, names: Sequence[str], view: reads.SuggestView
) -> list[Region]:
    """U3: the first-level regions of the towns the library holds whose name is in ``names``."""
    statement = regions_sql(view.where)
    rows = await _rows(session, statement, view, {'project': project, 'names': list(names)})
    return [Region(str(r[0]), str(r[1]), str(r[2]), int(r[3]), (str(r[4]),)) for r in rows]


async def candidate_keys(session: AsyncSession, names: Sequence[str]) -> dict[str, str]:
    """The key each candidate of the sentence has in the statements above (``_folded`` in SQL, so
    ``unaccent`` is the only fold: o-with-stroke and ae are not Python's NFKD)."""
    if not names:
        return {}
    rows = await session.execute(_CANDIDATE_KEYS, {'names': list(names)})
    return {str(r[0]): str(r[1]) for r in rows}


async def camera_pairs(session: AsyncSession, project: uuid.UUID) -> list[tuple[str, str]]:
    """U4: the library's distinct (make, model) pairs by a loose index scan of
    ``ix_photo_capture_camera``; a camera that wrote no make has the make ``''``."""
    rows = await session.execute(_CAMERA_PAIRS, {'project': project, 'cap': CAMERA_PAIR_LIMIT})
    return [(str(r[0] or ''), str(r[1])) for r in rows]


async def cameras_in_view(
    session: AsyncSession,
    project: uuid.UUID,
    pairs: Sequence[tuple[str, str]],
    view: reads.SuggestView,
) -> set[tuple[str, str]]:
    """U4b: the pairs among ``pairs`` that have a photo the library's list and the view show (not
    trashed, hidden or archived; no hide rule covers it)."""
    if not pairs:
        return set()
    binds = {
        'project': project,
        'makes': [make for make, _model in pairs],
        'models': [model for _make, model in pairs],
        **view.params,
    }
    rows = await session.execute(text(cameras_in_view_sql(view.where)), binds)
    return {(str(r[0]), str(r[1])) for r in rows}


async def home_latitude(session: AsyncSession, geonames_id: int) -> float | None:
    """H1: the latitude of a town of the data set, ``None`` when the data set lacks it."""
    value = (await session.execute(_HOME_LATITUDE, {'id': geonames_id})).scalar_one_or_none()
    return None if value is None else float(value)

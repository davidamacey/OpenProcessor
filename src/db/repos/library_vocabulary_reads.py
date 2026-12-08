"""The vocabulary reads of the understood sentence: whole names of the library, by set.

One statement per kind answers every candidate of a sentence at once (``= ANY(:names)`` over the
folded runs of the sentence, never one statement per candidate). A name is folded in SQL as the
parser folds a word: accents taken off (``unaccent``), lower case, every run of characters that is no
letter or digit one space. SQL is the only fold: :func:`candidate_keys` gives each candidate of the
sentence its key, every statement returns the keys of its rows, and the service meets the two by key
(PostgreSQL 18, "unaccent": https://www.postgresql.org/docs/18/unaccent.html). The view rule is the suggestions' (:mod:`src.db.repos.library_search_reads`):
a person a hide rule names, and a place, album or keyword no photo in view holds, is never read.

* U1 people: the named, visible people with a photo, through ``ix_entity_state_list``.
* U2 towns and U3 first-level regions, one statement: a loose index scan over ``ix_photo_places_filter``
  (a recursive common table expression, one probe per held town, never a group over the photos), the
  towns to ``geo_places`` by its primary key, never a scan of it; counts are capped. A region is also found by an
  alias (``geo_place_aliases``, "Algarve" for the Faro district): the typed names are probed in the table's key,
  which leads with the folded name, and joined to the regions the library holds.
* U4 the library's distinct (make, model) pairs by a loose index scan over ``ix_photo_capture_camera``
  (a recursive common table expression; PostgreSQL wiki, "Loose indexscan"); U4b how many photos in view
  each pair the sentence named has (capped, by the same index).
* U5 albums and keywords through ``ix_entity_state_list``; U6 classes through the project's class table.
* H1 the latitude of a home town (primary key of ``geo_places``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import ARRAY, Text, bindparam, text

from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos import library_search_reads as reads
from src.db.repos.person_faces import OWNING
from src.db.text_fold import folded_sql as _folded


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

NAME_LIMIT = 40
"""The most rows one kind returns for one sentence (a sentence names few things)."""
HELD_TOWN_CAP = 20_000
"""The most distinct held towns one request walks (a library holds hundreds to a few thousand)."""
COUNT_CAP = 1_000
"""A town's or region's photo count stops here: it only orders the alternatives of a name."""
CAMERA_PAIR_LIMIT = 2_000
"""The most (make, model) pairs read: a library holds a few hundred."""
CAMERA_CHECK_LIMIT = 400
CAMERA_COUNT_CAP = 1_000
"""The photos of one camera counted at most: enough to rank two makes one word names, bounded per pair."""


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
    aliases: tuple[tuple[str, str], ...] = ()
    """(key, display name) of each alias the sentence hit, for a key the region's own name did not answer."""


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
# U2 and U3 in one statement: the held places are WALKED, not grouped. A loose index scan of
# ix_photo_places_filter (project, country_code, admin1, geonames_id) probes the index once per distinct
# held town instead of reading every photo's entry (a recursive CTE; PostgreSQL wiki "Loose indexscan",
# https://wiki.postgresql.org/wiki/Loose_indexscan). A row comparison with a NULL admin1 is unknown, so
# the towns with an admin1 are walked by the three columns (as the camera pairs below) and the towns
# without one by country, a sentinel row (geonames_id -1) opening each country. The walk is cut at :cap
# towns. Only the towns and regions whose folded name is asked for are counted, each count cut at
# :count_cap photos (it only orders alternatives); under a view a count probes photo_state for its own
# capped rows, and a town or region with none in view is left out.
_WALK = (
    'WITH RECURSIVE by_region AS ('
    '(SELECT country_code, admin1, geonames_id FROM photo_places WHERE project_id = :project '
    'AND country_code IS NOT NULL AND admin1 IS NOT NULL AND geonames_id IS NOT NULL '
    'ORDER BY country_code, admin1, geonames_id LIMIT 1) '
    'UNION ALL '
    'SELECT n.country_code, n.admin1, n.geonames_id FROM by_region w, LATERAL ('
    'SELECT country_code, admin1, geonames_id FROM photo_places WHERE project_id = :project '
    'AND country_code IS NOT NULL AND admin1 IS NOT NULL AND geonames_id IS NOT NULL '
    'AND (country_code, admin1, geonames_id) > (w.country_code, w.admin1, w.geonames_id) '
    'ORDER BY country_code, admin1, geonames_id LIMIT 1) n), '
    'unregioned AS ('
    '(SELECT country_code, -1 AS geonames_id FROM photo_places WHERE project_id = :project '
    'AND country_code IS NOT NULL ORDER BY country_code LIMIT 1) '
    'UNION ALL '
    'SELECT n.country_code, n.geonames_id FROM unregioned w, LATERAL ('
    '(SELECT p.country_code, p.geonames_id, 0 AS step FROM photo_places p WHERE p.project_id = :project '
    'AND p.country_code = w.country_code AND p.admin1 IS NULL AND p.geonames_id > w.geonames_id '
    'ORDER BY p.geonames_id LIMIT 1) '
    'UNION ALL '
    '(SELECT p.country_code, -1, 1 FROM photo_places p WHERE p.project_id = :project '
    'AND p.country_code > w.country_code ORDER BY p.country_code LIMIT 1) '
    'ORDER BY step LIMIT 1) n), '
    'held AS (SELECT country_code, admin1, geonames_id FROM ('
    'SELECT country_code, admin1, geonames_id FROM by_region '
    'UNION ALL SELECT country_code, CAST(NULL AS text), geonames_id FROM unregioned '
    'WHERE geonames_id > 0) h LIMIT :cap), '
)
_COUNT = (
    'SELECT count(*) FROM (SELECT 1 FROM photo_places pp WHERE pp.project_id = :project '
    'AND pp.country_code = {place}.country_code AND {admin1} AND {tail}{{kept}} LIMIT :count_cap) counted'
)
_TOWN_COUNT = (
    '(SELECT ('
    + _COUNT.format(place='t', admin1='pp.admin1 = t.admin1', tail='pp.geonames_id = t.geonames_id')
    + ') + ('
    + _COUNT.format(
        place='t',
        admin1='t.admin1 IS NULL AND pp.admin1 IS NULL',
        tail='pp.geonames_id = t.geonames_id',
    )
    + ')) '
)
_PLACES = (
    _WALK + 'named AS (SELECT h.country_code, h.admin1, g.geonames_id, g.name, g.ascii_name, '  # nosec B608  constant fragments; values are bound
    f'g.admin1_code, g.admin1_name, {_folded("g.name")} AS key_name, '
    f'{_folded("g.ascii_name")} AS key_ascii '
    'FROM held h CROSS JOIN LATERAL (SELECT geonames_id, name, ascii_name, admin1_code, admin1_name '
    'FROM geo_places WHERE geonames_id = h.geonames_id LIMIT 1) g), '
    'matched_towns AS (SELECT * FROM named WHERE key_name = ANY(CAST(:names AS text[])) '
    'OR key_ascii = ANY(CAST(:names AS text[])) ORDER BY geonames_id LIMIT :n), '
    'regions AS (SELECT DISTINCT ON (country_code, admin1) country_code, admin1, admin1_name, '
    f'{_folded("admin1_name")} AS key_region FROM named WHERE admin1 IS NOT NULL '
    'ORDER BY country_code, admin1, geonames_id), '
    'matched_regions AS (SELECT * FROM ('
    'SELECT country_code, admin1, admin1_name, key_region AS key, CAST(NULL AS text) AS alias FROM regions '
    'WHERE key_region = ANY(CAST(:names AS text[])) '
    'UNION '
    'SELECT r.country_code, r.admin1, r.admin1_name, a.key_name, a.name FROM geo_place_aliases a '
    'JOIN regions r ON r.country_code = a.country_code AND r.admin1 = a.admin1_code '
    'WHERE a.key_name = ANY(CAST(:names AS text[]))) m LIMIT :n) '
    "SELECT 'town' AS kind, t.geonames_id, t.name, t.ascii_name, t.country_code, t.admin1_code, "
    't.admin1_name, c.n, t.key_name AS key_a, t.key_ascii AS key_b '
    'FROM matched_towns t, LATERAL (SELECT ' + _TOWN_COUNT + 'AS n) c WHERE c.n > 0 '
    'UNION ALL '
    "SELECT 'region', CAST(NULL AS integer), CAST(NULL AS text), CAST(NULL AS text), r.country_code, "
    'r.admin1, r.admin1_name, c.n, r.key, r.alias '
    'FROM matched_regions r, LATERAL (SELECT ('
    + _COUNT.format(place='r', admin1='pp.admin1 = r.admin1', tail='TRUE')
    + ') AS n) c WHERE c.n > 0'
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
    'SELECT make, model, photos FROM (SELECT c.make, c.model, '
    '(SELECT count(*) FROM (SELECT 1 FROM photo_capture pc '
    'JOIN photo_state s ON s.photo_key = pc.photo_key WHERE pc.project_id = :project '
    'AND pc.camera_make = c.make AND pc.camera_model = c.model AND {seen} LIMIT :count_cap) m) '
    "+ CASE WHEN c.make = '' THEN (SELECT count(*) FROM (SELECT 1 FROM photo_capture pc "
    'JOIN photo_state s ON s.photo_key = pc.photo_key WHERE pc.project_id = :project '
    'AND pc.camera_make IS NULL AND pc.camera_model = c.model AND {seen} LIMIT :count_cap) u) '
    'ELSE 0 END AS photos '
    'FROM unnest(CAST(:makes AS text[]), CAST(:models AS text[])) AS c(make, model)) t '
    'WHERE photos > 0'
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


def places_sql(view: Sequence[str]) -> str:
    """U2 and U3 under the view conjuncts ``view`` (none while no rule hides)."""
    return reads.kept_sql(_PLACES, reads.PLACE_IN_VIEW, view)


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


def _regions_by_name(rows: Sequence[Any]) -> list[Region]:
    """One :class:`Region` for each region of ``rows`` (a row for each name it answers to: its own and its
    aliases), holding every key the sentence hit and the alias display name of each key its own name did not
    answer (the first in name order when two aliases fold alike)."""
    keys: dict[tuple[str, str], set[str]] = {}
    own: dict[tuple[str, str], set[str]] = {}
    aliased: dict[tuple[str, str], dict[str, str]] = {}
    first: dict[tuple[str, str], Any] = {}
    for r in sorted(rows, key=lambda row: (str(row[8]), str(row[9] or ''))):
        region = (str(r[4]), str(r[5]))
        first.setdefault(region, r)
        keys.setdefault(region, set()).add(str(r[8]))
        if r[9] is None:
            own.setdefault(region, set()).add(str(r[8]))
        else:
            aliased.setdefault(region, {}).setdefault(str(r[8]), str(r[9]))
    return [
        Region(
            c,
            a,
            str(first[c, a][6]),
            int(first[c, a][7]),
            tuple(sorted(found)),
            tuple(
                (key, name)
                for key, name in sorted(aliased.get((c, a), {}).items())
                if key not in own.get((c, a), set())
            ),
        )
        for (c, a), found in keys.items()
    ]


async def places(
    session: AsyncSession, project: uuid.UUID, names: Sequence[str], view: reads.SuggestView
) -> tuple[list[Town], list[Region]]:
    """U2 and U3: the towns the library holds whose name or ascii name, and the first-level regions
    whose name or alias (``geo_place_aliases``), is in ``names``, most photos first (counts are capped, see ``COUNT_CAP``)."""
    binds = {
        'project': project,
        'names': list(names),
        'cap': HELD_TOWN_CAP,
        'count_cap': COUNT_CAP,
    }
    rows = await _rows(session, places_sql(view.where), view, binds)
    towns = [
        Town(
            int(r[1]),
            str(r[2]),
            str(r[3]),
            str(r[4]),
            r[5],
            r[6],
            int(r[7]),
            (str(r[8]), str(r[9])),
        )
        for r in rows
        if r[0] == 'town'
    ]
    regions = _regions_by_name([r for r in rows if r[0] == 'region'])
    return (
        sorted(towns, key=lambda t: (-t.photos, t.geonames_id)),
        sorted(regions, key=lambda r: (-r.photos, r.country, r.admin1_code)),
    )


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
) -> dict[tuple[str, str], int]:
    """U4b: the pairs among ``pairs`` that have a photo the library's list and the view show (not
    trashed, hidden or archived; no hide rule covers it), each with its photos in view counted up to
    :data:`CAMERA_COUNT_CAP`."""
    if not pairs:
        return {}
    binds = {
        'project': project,
        'count_cap': CAMERA_COUNT_CAP,
        'makes': [make for make, _model in pairs],
        'models': [model for _make, model in pairs],
        **view.params,
    }
    rows = await session.execute(text(cameras_in_view_sql(view.where)), binds)
    return {(str(r[0]), str(r[1])): int(r[2]) for r in rows}


async def home_latitude(session: AsyncSession, geonames_id: int) -> float | None:
    """H1: the latitude of a town of the data set, ``None`` when the data set lacks it."""
    value = (await session.execute(_HOME_LATITUDE, {'id': geonames_id})).scalar_one_or_none()
    return None if value is None else float(value)

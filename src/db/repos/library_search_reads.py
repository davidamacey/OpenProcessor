"""The reads of the library search: the ranked word matches, the photos of a class strongest first, and the
suggestions.

Every function takes a session inside ``project_tx``. The word list is the photos the library filter
keeps whose search copy matches the words (``ix_photo_search_doc``, GIN, read for the bound project by
the definer function ``op_photos_matching``: ``@@`` is not leakproof), ranked by ``ts_rank_cd``
(PostgreSQL 18, "Controlling Text Search": ranking search results) and cut to a bound. The class list is the
photos holding a class of a family by their best item of it (``ix_item_state_class_updated``). The
suggestions read small registries by their listing index (``ix_entity_state_list``), the project's
class table, and the place names of ``geo_places`` kept to the places the library holds
(``ix_photo_places_filter``, every column of it probed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, Integer, TextClause, bindparam, text

from src.db.repos.person_faces import OWNING
from src.db.repos.video_moment_reads import keeps
from src.db.search_config import SEARCH_CONFIG


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SUGGEST_LIMIT = 8


def ranked_words_sql(where: Sequence[str]) -> str:
    """The keys of the photos ``where`` keeps that match ``:search_words``, best first, at most
    ``:search_limit``; ties newest first. ``:search_plates`` says whether text read on objects (a plate)
    may match and weigh in the rank: while it is false the rank reads the document without it
    (``op_search_doc``)."""
    return (
        'SELECT s.photo_key FROM public.op_photos_matching('  # nosec B608  constant fragments; values are bound
        f"websearch_to_tsquery('{SEARCH_CONFIG}', CAST(:search_words AS text)), "
        'CAST(:search_plates AS boolean)) AS m(photo_key) '
        'JOIN photo_state s ON s.photo_key = m.photo_key '
        'JOIN photo_search ps ON ps.photo_key = s.photo_key '
        f'WHERE {" AND ".join(where)} '
        'ORDER BY ts_rank_cd(public.op_search_doc(ps.doc, CAST(:search_plates AS boolean)), '
        f"websearch_to_tsquery('{SEARCH_CONFIG}', CAST(:search_words AS text))) "
        'DESC, s.photo_key DESC LIMIT :search_limit'
    )


async def ranked_words(
    session: AsyncSession,
    where: Sequence[str],
    params: Mapping[str, Any],
    words: str,
    *,
    limit: int,
    plates: bool,
) -> list[int]:
    """The photo keys matching ``words`` inside the filter, best first; ``plates``: whether text read on
    objects (a plate) may match, which is whether the library's plate reading is on."""
    rows = await session.execute(
        text(ranked_words_sql(where)),
        {**params, 'search_words': words, 'search_limit': limit, 'search_plates': plates},
    )
    return [int(r[0]) for r in rows]


def ranked_plates_sql(where: Sequence[str]) -> str:
    """The keys of the photos ``where`` keeps (the filter, the view clauses and the plate test), newest
    first, at most ``:search_limit``: a typed plate has no better order than the photos' own."""
    return (
        f'SELECT s.photo_key FROM photo_state s WHERE {" AND ".join(where)} '  # nosec B608  constant fragments; values are bound
        'ORDER BY s.photo_key DESC LIMIT :search_limit'
    )


async def ranked_plates(
    session: AsyncSession, where: Sequence[str], params: Mapping[str, Any], *, limit: int
) -> list[int]:
    """The photo keys ``where`` keeps, newest first (``where`` carries the plate test)."""
    rows = await session.execute(text(ranked_plates_sql(where)), {**params, 'search_limit': limit})
    return [int(r[0]) for r in rows]


BEST_CANDIDATES_MAX = 5_000
"""The most photos of a class the class list ranks before the filter probes them, the strongest first; past it the
list is bounded (ten times the search's depth, so a filter that keeps one photo in ten still fills it)."""


def best_items_sql(where: Sequence[str]) -> str:
    """The photos the filter ``where`` keeps that hold an item of the classes ``:class_ids``, each as strong as its
    best item of them (a class a person validated counts 1, else the stored confidence), the strongest first (ties
    newest first), at most ``:class_cap``; each row carries how many candidates were ranked.

    The family's items are read by the project's class index and reduced to one row per photo; the strongest
    ``:class_read_cap`` of them are the candidates, and only those are probed in ``photo_state`` by its key."""
    return (
        'WITH c AS MATERIALIZED (SELECT st.photo_key, '  # nosec B608  constant fragments; values are bound
        'max(CASE WHEN st.class_validated THEN 1.0 ELSE COALESCE(st.class_confidence, 0.0) END) AS best '
        'FROM item_state st WHERE st.project_id = :class_project AND st.class_id = ANY(:class_ids) '
        'GROUP BY st.photo_key ORDER BY best DESC, st.photo_key DESC LIMIT :class_read_cap) '
        'SELECT c.photo_key, c.best, (SELECT count(*) FROM c) AS n_ranked FROM c '
        f'WHERE {keeps("c.photo_key", where)} ORDER BY c.best DESC, c.photo_key DESC LIMIT :class_cap'
    )


def best_items_text(where: Sequence[str]) -> TextClause:
    """:func:`best_items_sql` as the statement the class list runs, its ids bound as a typed array."""
    return text(best_items_sql(where)).bindparams(bindparam('class_ids', type_=ARRAY(Integer)))


async def best_items(
    session: AsyncSession,
    project: uuid.UUID,
    class_ids: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
    *,
    cap: int,
) -> tuple[list[tuple[int, float]], bool]:
    """``(photo_key, strength)`` of the photos of the classes ``class_ids`` the filter keeps, strongest first (at
    most ``cap``), and whether a bound cut the list (more photos could hold the class). No class reads nothing."""
    if not class_ids:
        return [], False
    rows = (
        await session.execute(
            best_items_text(where),
            {
                **params,
                'class_project': project,
                'class_ids': sorted(set(class_ids)),
                'class_read_cap': BEST_CANDIDATES_MAX,
                'class_cap': cap,
            },
        )
    ).all()
    ranked = int(rows[0][2]) if rows else 0
    found = [(int(r[0]), float(r[1])) for r in rows]
    return found, len(found) >= cap or ranked >= BEST_CANDIDATES_MAX


_KEYWORDS = (
    'SELECT es.path FROM entity_state es WHERE es.project_id = :project AND es.kind = :kind '
    "AND es.merged_into IS NULL AND NOT es.hidden AND es.state = 'active' "
    'AND es.path ILIKE :pattern{kept} ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)

# Under an exclusion rule's view (conjuncts over ``photo_state s``, see :func:`kept_sql`) a name is
# suggested only while a photo in view holds it: an album or a place whose photos are all hidden, or a
# person with no photo in view, would tell that the hidden photos exist. An empty album stays.
_ALBUMS = (
    'SELECT e.entity_id, es.name FROM entity_state es JOIN entities e ON e.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'album' AND es.merged_into IS NULL "
    "AND es.state = 'active' AND es.name ILIKE :pattern{kept} "
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
ALBUM_IN_VIEW = (
    ' AND (es.member_count = 0 OR EXISTS (SELECT 1 FROM membership_state m '
    'JOIN photo_state s ON s.photo_key = m.subject_key WHERE m.entity_key = es.entity_key '
    "AND m.subject_kind = 'photo' AND {tests}))"
)
# a person that holds a photo (member_count, ruling K4: a person with no face is never suggested), not
# hidden, not merged away; its name starts with the typed words; the project's persons are walked
# through ix_entity_state_list, most photos first
_PEOPLE = (
    'SELECT e.entity_id, es.name FROM entity_state es JOIN entities e ON e.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'person' AND es.merged_into IS NULL "
    'AND NOT es.hidden AND es.member_count > 0 AND es.name ILIKE :pattern '
    'AND es.entity_key <> ALL(CAST(:exclude AS bigint[])){kept} '
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
PERSON_IN_VIEW = (
    ' AND EXISTS (SELECT 1 FROM face_state vfs JOIN faces vf ON vf.face_key = vfs.face_key '
    'JOIN photo_state s ON s.photo_key = vf.photo_key WHERE vfs.person_entity_key = es.entity_key '
    'AND vfs.person_state = ANY(CAST(:owning AS text[])) AND {tests})'
)
PLACE_IN_VIEW = (
    ' AND EXISTS (SELECT 1 FROM photo_state s WHERE s.photo_key = pp.photo_key AND {tests})'
)


def kept_sql(template: str, probe: str, view: Sequence[str]) -> str:
    """``template`` with ``probe`` filled by the view's conjuncts (nothing while no rule hides)."""
    return template.format(kept=probe.format(tests=' AND '.join(view)) if view else '')


# a class a hide rule names is never offered (:hidden, the names of the enabled hide class rules)
_CLASSES = text(
    'SELECT pc.name FROM project_classes pc WHERE pc.project_id = :project AND NOT pc.deprecated '
    'AND pc.merged_into IS NULL AND pc.name ILIKE :pattern '
    'AND pc.name <> ALL(CAST(:hidden AS text[])) ORDER BY pc.name LIMIT :n'
)
# the names of geo_places that start with the typed words, kept to those the library holds: the
# probe names all four columns of ix_photo_places_filter. The library's own places come first (a few
# thousand rows through the project's index, once), then each is read from geo_places by its primary
# key and tested against the typed words: the gazetteer (about 227,000 rows) is never scanned. Started
# from geo_places, the planner scanned all of it for every keystroke (343 ms).
_PLACES = (
    'WITH mine AS MATERIALIZED (SELECT DISTINCT pp.geonames_id, pp.country_code, pp.admin1 '
    'FROM photo_places pp WHERE pp.project_id = :project AND pp.geonames_id IS NOT NULL{kept}) '
    'SELECT g.geonames_id, g.name, g.country_code, g.admin1_code, g.admin1_name '
    'FROM mine m JOIN geo_places g ON g.geonames_id = m.geonames_id '
    'AND g.country_code = m.country_code AND g.admin1_code IS NOT DISTINCT FROM m.admin1 '
    'WHERE (g.ascii_name ILIKE :pattern OR g.name ILIKE :pattern) '
    'ORDER BY g.population DESC NULLS LAST, g.geonames_id LIMIT :n'
)
# The first-level regions the library holds, each named by the first row of its (country, code)
# (``ix_geo_places_admin1``, the name :func:`library_place_reads.admin1_names` gives), then tested. The
# country is cast to ``char(2)``, the type of ``geo_places.country_code``, so the index is the one compared.
_ADMIN1 = (
    'WITH mine AS MATERIALIZED (SELECT DISTINCT pp.country_code, pp.admin1 FROM photo_places pp '
    'WHERE pp.project_id = :project AND pp.admin1 IS NOT NULL{kept}) '
    'SELECT m.country_code, m.admin1 AS admin1_code, n.admin1_name FROM mine m '
    'CROSS JOIN LATERAL (SELECT g.admin1_name FROM geo_places g '
    'WHERE g.country_code = CAST(m.country_code AS char(2)) '
    'AND g.admin1_code = m.admin1 AND g.admin1_name IS NOT NULL ORDER BY g.geonames_id LIMIT 1) n '
    'WHERE n.admin1_name ILIKE :pattern ORDER BY n.admin1_name, m.country_code LIMIT :n'
)
_COUNTRIES = (
    'SELECT DISTINCT pp.country_code FROM photo_places pp WHERE pp.project_id = :project '
    'AND pp.country_code = ANY(:codes){kept}'
)


def _like(prefix: str) -> str:
    escaped = prefix.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')
    return f'{escaped}%'


@dataclass(frozen=True)
class SuggestView:
    """What an exclusion rule takes out of the suggestions: the persons a hide rule names, and the
    names no photo in view holds (``where``: conjuncts over ``photo_state s``, ``params`` bound)."""

    exclude_keys: Sequence[int] = ()
    where: Sequence[str] = ()
    params: Mapping[str, Any] = field(default_factory=dict)


NO_VIEW = SuggestView()


async def named_rows(
    session: AsyncSession, statement: str, view: SuggestView, binds: Mapping[str, Any]
) -> Sequence[Any]:
    rows = await session.execute(text(statement), {**view.params, **binds})
    return rows.all()


def keywords_sql(view: Sequence[str]) -> str:
    """The keyword suggestions; under a view a keyword no photo in view holds is left out, as an
    album (an unused keyword stays)."""
    return kept_sql(_KEYWORDS, ALBUM_IN_VIEW, view)


async def suggest_keywords(
    session: AsyncSession, project: uuid.UUID, prefix: str, view: SuggestView = NO_VIEW
) -> list[str]:
    """The keyword paths whose path starts with ``prefix``, most photos first; never a keyword whose
    photos ``view`` all hides."""
    binds = {'project': project, 'kind': 'keyword', 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    return [str(r[0]) for r in await named_rows(session, keywords_sql(view.where), view, binds)]


async def suggest_albums(
    session: AsyncSession, project: uuid.UUID, prefix: str, view: SuggestView = NO_VIEW
) -> list[tuple[uuid.UUID, str]]:
    """``(album uuid, title)`` of the albums whose title starts with ``prefix``, but an album whose
    photos ``view`` all hides."""
    statement = kept_sql(_ALBUMS, ALBUM_IN_VIEW, view.where)
    binds = {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    return [(r[0], str(r[1])) for r in await named_rows(session, statement, view, binds)]


async def suggest_people(
    session: AsyncSession, project: uuid.UUID, prefix: str, view: SuggestView = NO_VIEW
) -> list[tuple[uuid.UUID, str]]:
    """``(person uuid, name)`` of the named, visible people with a photo whose name starts with
    ``prefix``, most photos first; never a person a hide rule names or with no photo in ``view``."""
    statement = kept_sql(_PEOPLE, PERSON_IN_VIEW, view.where)
    binds = {
        'project': project,
        'pattern': _like(prefix),
        'n': SUGGEST_LIMIT,
        'exclude': sorted(view.exclude_keys),
        'owning': list(OWNING),
    }
    return [(r[0], str(r[1])) for r in await named_rows(session, statement, view, binds)]


async def suggest_classes(
    session: AsyncSession, project: uuid.UUID, prefix: str, hidden: Sequence[str] = ()
) -> list[str]:
    """The class names that start with ``prefix``, but those in ``hidden`` (a hide rule names
    them)."""
    rows = await session.execute(
        _CLASSES,
        {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT, 'hidden': list(hidden)},
    )
    return [str(r[0]) for r in rows]


async def suggest_towns(
    session: AsyncSession, project: uuid.UUID, prefix: str, view: SuggestView = NO_VIEW
) -> list[tuple[int, str, str, str | None, str | None]]:
    """``(geonames_id, name, country, admin1 code, admin1 name)`` of the towns that start with
    ``prefix`` and hold photos of the library in ``view``, the largest first."""
    statement = kept_sql(_PLACES, PLACE_IN_VIEW, view.where)
    binds = {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    rows = await named_rows(session, statement, view, binds)
    return [(int(r[0]), str(r[1]), str(r[2]), r[3], r[4]) for r in rows]


async def suggest_regions(
    session: AsyncSession, project: uuid.UUID, prefix: str, view: SuggestView = NO_VIEW
) -> list[tuple[str, str, str]]:
    """``(country, admin1 code, admin1 name)`` of the first-level regions that start with ``prefix``
    and hold photos of the library in ``view``."""
    statement = kept_sql(_ADMIN1, PLACE_IN_VIEW, view.where)
    binds = {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    return [
        (str(r[0]), str(r[1]), str(r[2])) for r in await named_rows(session, statement, view, binds)
    ]


async def countries_held(
    session: AsyncSession, project: uuid.UUID, codes: Sequence[str], view: SuggestView = NO_VIEW
) -> set[str]:
    """The country codes among ``codes`` that hold photos of the library in ``view``
    (``ix_photo_places_filter``)."""
    if not codes:
        return set()
    statement = kept_sql(_COUNTRIES, PLACE_IN_VIEW, view.where)
    binds = {'project': project, 'codes': sorted(set(codes))}
    return {str(r[0]) for r in await named_rows(session, statement, view, binds)}

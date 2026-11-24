"""The reads of the library search: the ranked word matches and the suggestions.

Every function takes a session inside ``project_tx``. The word list is the photos the library filter
keeps whose search copy matches the words (``ix_photo_search_doc``, GIN), ranked by ``ts_rank_cd``
(PostgreSQL 18, "Controlling Text Search": ranking search results) and cut to a bound. The
suggestions read small registries by their listing index (``ix_entity_state_list``), the project's
class table, and the place names of ``geo_places`` kept to the places the library holds
(``ix_photo_places_filter``, every column of it probed).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

SUGGEST_LIMIT = 8


def ranked_words_sql(where: Sequence[str]) -> str:
    """The keys of the photos ``where`` keeps that match ``:search_words``, best first, at most
    ``:search_limit``; ties newest first."""
    return (
        'SELECT s.photo_key FROM photo_state s '  # nosec B608  constant fragments; values are bound
        'JOIN photo_search ps ON ps.photo_key = s.photo_key '
        f'WHERE {" AND ".join(where)} '
        "AND ps.doc @@ websearch_to_tsquery('simple', CAST(:search_words AS text)) "
        "ORDER BY ts_rank_cd(ps.doc, websearch_to_tsquery('simple', CAST(:search_words AS text))) "
        'DESC, s.photo_key DESC LIMIT :search_limit'
    )


async def ranked_words(
    session: AsyncSession,
    where: Sequence[str],
    params: Mapping[str, Any],
    words: str,
    *,
    limit: int,
) -> list[int]:
    """The photo keys matching ``words`` inside the filter, best first."""
    rows = await session.execute(
        text(ranked_words_sql(where)), {**params, 'search_words': words, 'search_limit': limit}
    )
    return [int(r[0]) for r in rows]


_KEYWORDS = text(
    'SELECT es.path FROM entity_state es WHERE es.project_id = :project AND es.kind = :kind '
    "AND es.merged_into IS NULL AND NOT es.hidden AND es.state = 'active' "
    'AND es.path ILIKE :pattern ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
_ALBUMS = text(
    'SELECT e.entity_id, es.name FROM entity_state es JOIN entities e ON e.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'album' AND es.merged_into IS NULL "
    "AND es.state = 'active' AND es.name ILIKE :pattern "
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
# a person that holds a photo (member_count, ruling K4: a person with no face is never suggested), not
# hidden, not merged away; its name starts with the typed words; the project's persons are walked
# through ix_entity_state_list, most photos first
_PEOPLE = text(
    'SELECT e.entity_id, es.name FROM entity_state es JOIN entities e ON e.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'person' AND es.merged_into IS NULL "
    'AND NOT es.hidden AND es.member_count > 0 AND es.name ILIKE :pattern '
    'AND es.entity_key <> ALL(CAST(:exclude AS bigint[])) '
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :n'
)
_CLASSES = text(
    'SELECT pc.name FROM project_classes pc WHERE pc.project_id = :project AND NOT pc.deprecated '
    'AND pc.merged_into IS NULL AND pc.name ILIKE :pattern ORDER BY pc.name LIMIT :n'
)
# the names of geo_places that start with the typed words, kept to those the library holds: the
# probe names all four columns of ix_photo_places_filter
_PLACES = text(
    'SELECT g.geonames_id, g.name, g.country_code, g.admin1_code, g.admin1_name '
    'FROM geo_places g WHERE (g.ascii_name ILIKE :pattern OR g.name ILIKE :pattern) '
    'AND EXISTS (SELECT 1 FROM photo_places pp WHERE pp.project_id = :project '
    'AND pp.country_code = g.country_code AND pp.admin1 IS NOT DISTINCT FROM g.admin1_code '
    'AND pp.geonames_id = g.geonames_id) '
    'ORDER BY g.population DESC NULLS LAST, g.geonames_id LIMIT :n'
)
_ADMIN1 = text(
    'SELECT DISTINCT g.country_code, g.admin1_code, g.admin1_name FROM geo_places g '
    'WHERE g.admin1_name ILIKE :pattern AND g.admin1_code IS NOT NULL '
    'AND EXISTS (SELECT 1 FROM photo_places pp WHERE pp.project_id = :project '
    'AND pp.country_code = g.country_code AND pp.admin1 = g.admin1_code) '
    'ORDER BY g.admin1_name, g.country_code LIMIT :n'
)
_COUNTRIES = text(
    'SELECT DISTINCT pp.country_code FROM photo_places pp WHERE pp.project_id = :project '
    'AND pp.country_code = ANY(:codes)'
)


def _like(prefix: str) -> str:
    escaped = prefix.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')
    return f'{escaped}%'


async def suggest_keywords(session: AsyncSession, project: uuid.UUID, prefix: str) -> list[str]:
    """The keyword paths whose path starts with ``prefix``, most photos first."""
    rows = await session.execute(
        _KEYWORDS,
        {'project': project, 'kind': 'keyword', 'pattern': _like(prefix), 'n': SUGGEST_LIMIT},
    )
    return [str(r[0]) for r in rows]


async def suggest_albums(
    session: AsyncSession, project: uuid.UUID, prefix: str
) -> list[tuple[uuid.UUID, str]]:
    """``(album uuid, title)`` of the albums whose title starts with ``prefix``."""
    rows = await session.execute(
        _ALBUMS, {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    )
    return [(r[0], str(r[1])) for r in rows]


async def suggest_people(
    session: AsyncSession, project: uuid.UUID, prefix: str, exclude_keys: Sequence[int] = ()
) -> list[tuple[uuid.UUID, str]]:
    """``(person uuid, name)`` of the named, visible people with a photo whose name starts with
    ``prefix``, most photos first; the persons of ``exclude_keys`` (a hide rule names them) never."""
    rows = await session.execute(
        _PEOPLE,
        {
            'project': project,
            'pattern': _like(prefix),
            'n': SUGGEST_LIMIT,
            'exclude': sorted(exclude_keys),
        },
    )
    return [(r[0], str(r[1])) for r in rows]


async def suggest_classes(session: AsyncSession, project: uuid.UUID, prefix: str) -> list[str]:
    """The class names that start with ``prefix``."""
    rows = await session.execute(
        _CLASSES, {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    )
    return [str(r[0]) for r in rows]


async def suggest_towns(
    session: AsyncSession, project: uuid.UUID, prefix: str
) -> list[tuple[int, str, str, str | None, str | None]]:
    """``(geonames_id, name, country, admin1 code, admin1 name)`` of the towns that start with
    ``prefix`` and hold photos of the library, the largest first."""
    rows = await session.execute(
        _PLACES, {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    )
    return [(int(r[0]), str(r[1]), str(r[2]), r[3], r[4]) for r in rows]


async def suggest_regions(
    session: AsyncSession, project: uuid.UUID, prefix: str
) -> list[tuple[str, str, str]]:
    """``(country, admin1 code, admin1 name)`` of the first-level regions that start with ``prefix``
    and hold photos of the library."""
    rows = await session.execute(
        _ADMIN1, {'project': project, 'pattern': _like(prefix), 'n': SUGGEST_LIMIT}
    )
    return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]


async def countries_held(
    session: AsyncSession, project: uuid.UUID, codes: Sequence[str]
) -> set[str]:
    """The country codes among ``codes`` that hold photos of the library (``ix_photo_places_filter``)."""
    if not codes:
        return set()
    rows = await session.execute(_COUNTRIES, {'project': project, 'codes': sorted(set(codes))})
    return {str(r[0]) for r in rows}

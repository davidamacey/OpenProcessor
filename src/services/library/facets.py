"""Facets: how many photos each value of a field would leave in the list the filter keeps.

``GET {L}/facets`` runs one grouped statement per asked field over the photos :func:`query.build`
keeps, most photos first and ties by value, at most ``limit`` values per field, with how many values each
field has in all (``values_total``) so a screen can say how many it is not showing. Each family names
the facets it serves (``FacetSpec``); a facet whose family has not landed refuses with
``FilterNotMovedError`` (400). A value is the one the filter field takes, so the screen toggles it
into the filter as it is; the facet name equals the rule field name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.queries.library_filter import facet_sql, refuse_pending_facets
from src.db.repos.library_facets import facet_rows
from src.db.session import project_tx
from src.domain.country_names import country_name
from src.domain.display_names import class_display_name
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, serves_places
from src.schemas.curation.library_browse import Facets, FacetValue
from src.services.library import query, timeline


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_browse import FacetField, FacetsQuery


# a facet whose label the database cannot spell (``geo_places`` holds towns, not country names)
_NAMED: dict[str, Callable[[str], str]] = {
    'place_country': country_name,
    'class_name': class_display_name,
}


async def facets(session: AsyncSession, project_id: uuid.UUID, q: FacetsQuery) -> Facets:
    """The values of each of ``q.fields`` (each asked once) with their photo counts in the list the
    filter of ``q`` keeps.

    Raises:
        FilterNotMovedError: a pending facet or filter field (400).
        ValueError: a malformed filter value (400).
    """
    asked: list[FacetField] = list(dict.fromkeys(q.fields))
    refuse_pending_facets(asked)
    f = timeline.filter_of(q)
    out: dict[FacetField, list[FacetValue]] = {}
    totals: dict[FacetField, int] = {}
    async with project_tx(session, project_id):
        scope = await timeline.scope_for(session, project_id, f)
        built = query.build(scope, query.ListSpec(f))
        params = {**built.params, 'facet_lim': q.limit}
        for field in asked:
            if field == 'place_country' and not serves_places(
                scope.location_policy or DEFAULT_LOCATION_POLICY
            ):
                out[field], totals[field] = [], 0
                continue
            sql = facet_sql(field, built.where, limit_param='facet_lim')
            rows = await facet_rows(session, sql, params)
            out[field] = [
                FacetValue(value=str(v), label=_NAMED.get(field, str)(str(lb)), count=int(n))
                for v, lb, n, _total in rows
            ]
            totals[field] = int(rows[0][3]) if rows else 0
    return Facets(fields=out, values_total=totals)


__all__ = ['facets']

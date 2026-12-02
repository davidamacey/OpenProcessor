"""The walk over the ``{L}`` route table that finds every route serving a list of photos; the route
table test and the exclusion surface test both read it."""

from __future__ import annotations

import typing
from typing import Any

from _route_helpers import api_routes

from src.main import app
from src.schemas.curation.library_organise import PhotoTile


if typing.TYPE_CHECKING:
    from pydantic import BaseModel


LIBRARY = '/curation/projects/{project}/library/'
# answers about a photo list that carry no tile: bucket counts, positions, neighbours
PHOTO_LIST_ANSWERS = frozenset(
    {'TimelineBuckets', 'TimelineLocate', 'PhotoNeighbours', 'Facets', 'RulePreview'}
)


def _tiles(model: type[BaseModel]) -> bool:
    for field in model.model_fields.values():
        for arg in typing.get_args(field.annotation):
            if isinstance(arg, type) and issubclass(arg, PhotoTile):
                return True
    return False


# Lists of the photos a rule covers, which exist to be decided: the view clauses must not hide them from
# the person deciding, so they are not built through ``query.build()``. Another library's rule is a 404
# and its photos are in no list (tests/library/test_exclusion_review.py).
COVERED_PHOTO_LISTS = frozenset({'ExclusionCandidates'})
# Lists of the photos a person may still choose for a place (a print slot), read by the memories' eligibility
# rule (``Eligibility.where_added``) over ``photo_state`` instead of ``query.build()``; the rule is proved
# against a database by the memory candidates test the surface table names, and the unit test of the print
# candidates proves the rule reaches the statement.
ELIGIBILITY_LISTS = frozenset({'PrintCandidates'})
# The locked folder's own list is the opposite of a view: it holds the photos every other list leaves out
# and answers only an unlocked session, so it is not asked to apply the view clauses. Its case is
# ``tests/library/test_locked_surfaces.py``.
LOCKED_PHOTO_LISTS = frozenset({'LockedPage'})


def list_routes() -> list[Any]:
    found = []
    for route in api_routes(app):
        if not route.path.startswith(LIBRARY):
            continue
        model = route.response_model
        if isinstance(model, type) and model.__name__ in COVERED_PHOTO_LISTS | LOCKED_PHOTO_LISTS:
            continue
        if isinstance(model, type) and (_tiles(model) or model.__name__ in PHOTO_LIST_ANSWERS):
            found.append(route)
    return found


def locked_list_routes() -> list[Any]:
    """The routes that serve the locked folder's photos (the folder's own list)."""
    return [
        route
        for route in api_routes(app)
        if route.path.startswith(LIBRARY)
        and isinstance(route.response_model, type)
        and route.response_model.__name__ in LOCKED_PHOTO_LISTS
    ]

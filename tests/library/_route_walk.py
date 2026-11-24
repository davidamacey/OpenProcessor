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


def list_routes() -> list[Any]:
    found = []
    for route in api_routes(app):
        if not route.path.startswith(LIBRARY):
            continue
        model = route.response_model
        if isinstance(model, type) and (_tiles(model) or model.__name__ in PHOTO_LIST_ANSWERS):
            found.append(route)
    return found

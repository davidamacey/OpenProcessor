"""Every ``{L}`` route that serves a list of photos builds it through ``query.build()``.

Offline: each such route's handler is called with a session that holds no transaction and with
``query.build`` replaced by a probe that stops the call; a route that reads its photos any other
way never reaches the probe. A later lane's list route is found the same way (its answer serves
``PhotoTile`` rows, or is one of the photo-list answers named below), so it is checked without a
line here.
"""

from __future__ import annotations

import inspect
import sys
import typing
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _route_helpers import api_routes
from fastapi import Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.queries.library_filter import LibraryScope
from src.main import app
from src.schemas.curation.library_organise import PhotoTile
from src.services.library import query


LIBRARY = '/curation/projects/{project}/library/'
# answers about a photo list that carry no tile: bucket counts, positions, neighbours
PHOTO_LIST_ANSWERS = frozenset(
    {'TimelineBuckets', 'TimelineLocate', 'PhotoNeighbours', 'Facets', 'RulePreview'}
)
PROJECT = uuid.uuid4()


class BuildCalled(BaseException):
    """Raised by the probe in place of ``query.build``."""


def _tiles(model: type[BaseModel]) -> bool:
    for field in model.model_fields.values():
        for arg in typing.get_args(field.annotation):
            if isinstance(arg, type) and issubclass(arg, PhotoTile):
                return True
    return False


def _list_routes() -> list[Any]:
    found = []
    for route in api_routes(app):
        if not route.path.startswith(LIBRARY):
            continue
        model = route.response_model
        if isinstance(model, type) and (_tiles(model) or model.__name__ in PHOTO_LIST_ANSWERS):
            found.append(route)
    return found


def _argument(name: str, annotation: Any, session: Any) -> Any:
    base = (
        typing.get_args(annotation)[0]
        if typing.get_origin(annotation) is typing.Annotated
        else annotation
    )
    if base is AsyncSession:
        return session
    if base is Request:
        return MagicMock(spec=Request)
    if isinstance(base, type) and issubclass(base, BaseModel):
        extra = base.model_config.get('json_schema_extra')
        examples = extra.get('examples') if isinstance(extra, dict) else None
        return base.model_validate(examples[0]) if isinstance(examples, list) else base()
    if name.endswith('_id'):
        return uuid.uuid4().hex
    msg = f'no test value for the parameter {name!r}'
    raise AssertionError(msg)


def test_the_library_has_list_routes() -> None:
    paths = {r.path.removeprefix(LIBRARY) for r in _list_routes()}
    assert {
        'timeline/buckets',
        'timeline/photos',
        'timeline/locate',
        'photos/{image_id}/neighbours',
        'smart_albums/preview',
        'smart_albums/{smart_album_id}/photos',
        'facets',
    } <= paths


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'route', _list_routes(), ids=lambda r: f'{sorted(r.original_route.methods)[0]} {r.path}'
)
async def test_every_library_list_route_builds_through_query_build(
    route: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def probe(*_a: Any, **_k: Any) -> Any:
        raise BuildCalled

    monkeypatch.setattr(query, 'build', probe)
    monkeypatch.setattr(
        query, 'library_scope', AsyncMock(return_value=LibraryScope(project_id=PROJECT))
    )
    module = sys.modules[route.endpoint.__module__]
    if hasattr(module, 'current_project_id'):
        monkeypatch.setattr(module, 'current_project_id', lambda: PROJECT)
    session = MagicMock(spec=AsyncSession)
    session.in_transaction.return_value = False
    hints = typing.get_type_hints(route.endpoint, include_extras=True)
    kwargs = {
        name: _argument(name, hints[name], session)
        for name in inspect.signature(route.endpoint).parameters
    }
    with pytest.raises(BuildCalled):
        await route.endpoint(**kwargs)

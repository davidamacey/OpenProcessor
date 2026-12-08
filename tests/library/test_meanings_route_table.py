"""The routes of the things of a library: they need a library project, and no answer carries an
integer key (INTERFACE section 12: wire ids at the route, keys inside)."""

from __future__ import annotations

import typing
from typing import Any

import pytest
from _route_helpers import api_routes
from pydantic import BaseModel

from src.main import app


LIBRARY = '/curation/projects/{project}/library/'


def _routes() -> list[Any]:
    """The routes of the things: under ``meanings`` and the ``meanings`` of one photo."""
    return [
        r
        for r in api_routes(app)
        if r.path.startswith(LIBRARY)
        and (r.path.removeprefix(LIBRARY).startswith('meanings') or r.path.endswith('/meanings'))
    ]


def _models(model: type[BaseModel], seen: set[type]) -> typing.Iterator[type[BaseModel]]:
    if model in seen:
        return
    seen.add(model)
    yield model
    for field in model.model_fields.values():
        for arg in (field.annotation, *typing.get_args(field.annotation)):
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                yield from _models(arg, seen)


def test_the_lane_serves_its_routes() -> None:
    served = {
        (m, r.path.removeprefix(LIBRARY)) for r in _routes() for m in r.original_route.methods
    }
    assert {
        ('GET', 'meanings'),
        ('GET', 'meanings/status'),
        ('GET', 'meanings/{meaning_id}'),
        ('GET', 'meanings/{meaning_id}/photos'),
        ('DELETE', 'meanings/{meaning_id}/photos/{photo_id}'),
        ('GET', 'photos/{photo_id}/meanings'),
        ('POST', 'meanings/build'),
    } <= served


@pytest.mark.parametrize('route', _routes(), ids=lambda r: r.path.removeprefix(LIBRARY))
def test_no_answer_carries_an_integer_key(route: Any) -> None:
    model = route.response_model
    assert isinstance(model, type), 'every route has a response model'
    for m in _models(model, set()):
        for name in m.model_fields:
            assert not name.endswith('_key'), f'{m.__name__}.{name} looks like a stored key'
            assert 'entity_key' not in name, f'{m.__name__}.{name}'

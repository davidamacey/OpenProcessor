"""A route that takes a query model with `extra='forbid'` must take every query parameter inside that model.

FastAPI validates the whole query string against the model, so a separate `Query()` parameter next to it is
refused as an extra input on every request (the health report's `closed` was a 422 until it moved in).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.routing import APIRoute
from pydantic import BaseModel
from starlette.routing import Mount

from src.app.factory import create_app


if TYPE_CHECKING:
    from fastapi._compat import ModelField
    from fastapi.dependencies.models import Dependant


def _query_fields(dep: Dependant) -> list[ModelField]:
    found = list(dep.query_params)
    for sub in dep.dependencies:
        found.extend(_query_fields(sub))
    return found


def _is_forbid_model(annotation: object) -> bool:
    return (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and annotation.model_config.get('extra') == 'forbid'
    )


def _api_routes(routes: list) -> list[APIRoute]:
    """Every APIRoute under ``routes``, through the lazily included routers and mounted sub-apps."""
    found: list[APIRoute] = []
    for route in routes:
        if isinstance(route, APIRoute):
            found.append(route)
        elif isinstance(route, Mount):
            found.extend(_api_routes(list(route.routes)))
        elif hasattr(route, 'original_router'):
            found.extend(_api_routes(list(route.original_router.routes)))
    return found


def mixed_routes(app: FastAPI) -> list[str]:
    bad = []
    for route in _api_routes(list(app.routes)):
        fields = _query_fields(route.dependant)
        if len(fields) > 1 and any(_is_forbid_model(f.field_info.annotation) for f in fields):
            bad.append(f'{sorted(route.methods or ())[0]} {route.path}: {[f.name for f in fields]}')
    return sorted(bad)


def test_no_route_mixes_a_forbid_extra_query_model_with_other_query_parameters() -> None:
    app = create_app()
    assert len(_api_routes(list(app.routes))) > 100
    assert mixed_routes(app) == []

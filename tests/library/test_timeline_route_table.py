"""The two timeline routes are mounted on the library's table with their wire models, need a library
project, and map a stale revision to the 409 the rest of the library answers."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from _route_helpers import api_routes
from fastapi import HTTPException

from src.main import app
from src.routers.curation import library_create
from src.schemas.curation.library_timeline import MemoryTimeline, MemoryTimelineWrite
from src.services.library import timelines
from src.services.library.scope import require_library
from src.services.record.human import RevisionConflictError


PATH = '/curation/projects/{project}/library/memories/{memory_id}/timeline'


def _routes() -> dict[str, Any]:
    return {
        method: ctx.original_route
        for ctx in api_routes(app)
        if ctx.path == PATH
        for method in ctx.original_route.methods
    }


def test_get_and_put_are_mounted_with_the_wire_models_and_need_a_library() -> None:
    found = _routes()
    assert set(found) == {'GET', 'PUT'}
    for route in found.values():
        assert route.response_model is MemoryTimeline
        assert [d.call for d in route.dependant.dependencies if d.call is require_library]
    assert 'body' in {p.name for p in found['PUT'].dependant.body_params}
    assert found['PUT'].dependant.body_params[0].field_info.annotation is MemoryTimelineWrite


def test_a_stale_revision_answers_409_revision_conflict_with_the_current_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def stale(*_a: Any, **_k: Any) -> Any:
        raise RevisionConflictError('entity', 5, 0, 3)

    monkeypatch.setattr(timelines, 'put_timeline', stale)
    monkeypatch.setattr(library_create, 'current_project_id', lambda: uuid.UUID(int=1))
    body = MemoryTimelineWrite.model_validate(
        {
            'timeline': {
                'version': 1,
                'preset': 'landscape_1080p',
                'fps': 30,
                'music': None,
                'title_card': None,
                'items': [],
                'end_card': None,
            },
            'expected_revision': 0,
        }
    )
    with pytest.raises(HTTPException) as lost:
        asyncio.run(library_create.put_memory_timeline('m', body))
    detail: Any = lost.value.detail
    assert lost.value.status_code == 409
    assert detail['error'] == 'revision_conflict'
    assert detail['current_revision'] == 3

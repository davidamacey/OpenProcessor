"""A playback query with no ``supported`` is valid: the browser said yes to no probe.

A list query parameter with no value is absent from the query string (the web client's ``qs()`` drops an empty
array), so a required ``supported`` answered every first ``GET .../motion/playback`` with 422 and a Live Photo
never played. The route tests always sent a value, so none of them saw the empty call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Query
from fastapi.testclient import TestClient

from src.schemas.curation.library_video import PlaybackQuery


CONTRACT = Path(__file__).resolve().parents[2] / 'contracts' / 'openapi' / 'curation.json'
PLAYBACK_PATHS = (
    '/curation/projects/{project}/library/photos/{image_id}/motion/playback',
    '/curation/projects/{project}/library/videos/{image_id}/playback',
)


def _app() -> TestClient:
    app = FastAPI()

    @app.get('/p')
    def plan(query: Annotated[PlaybackQuery, Query()]) -> dict[str, Any]:
        return {'supported': query.supported, 'failed': query.failed}

    return TestClient(app)


def test_a_query_with_no_parameter_is_an_empty_set() -> None:
    answered = _app().get('/p')
    assert answered.status_code == 200
    assert answered.json() == {'supported': [], 'failed': []}


def test_a_probe_key_still_reaches_the_plan() -> None:
    assert _app().get('/p', params=[('supported', 'original')]).json()['supported'] == ['original']


def test_the_served_contract_does_not_require_supported() -> None:
    spec = json.loads(CONTRACT.read_text(encoding='utf-8'))
    for path in PLAYBACK_PATHS:
        parameters = spec['paths'][path]['get']['parameters']
        supported = next(p for p in parameters if p['name'] == 'supported')
        assert not supported.get('required'), path

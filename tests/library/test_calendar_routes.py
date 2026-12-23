"""The calendar routes: what is mounted, that there is no reconnect route, and that a 422 never echoes
the sign-in address (it holds the one-time code)."""

from __future__ import annotations

from typing import Any

import pytest
from _full_app import full_openapi
from _route_helpers import api_routes
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.main import app
from src.routers.curation import library_calendar as routes
from src.schemas.curation.library_calendar import CalendarAccount


CANARY = 'CODE-CANARY-4Z'
CALENDAR = '/curation/projects/{project}/library/calendar'
PREFIX = f'{CALENDAR}/accounts'


def _paths() -> set[tuple[str, str]]:
    return {
        (m, r.path)
        for r in api_routes(app)
        if r.path.startswith(CALENDAR)
        for m in r.original_route.methods
    }


def test_the_sign_in_routes_are_mounted() -> None:
    mounted = _paths()
    assert ('GET', PREFIX) in mounted
    assert ('POST', f'{PREFIX}/google/start') in mounted
    assert ('POST', f'{PREFIX}/google/complete') in mounted
    assert ('DELETE', f'{PREFIX}/{{account_id}}') in mounted
    assert ('GET', f'{PREFIX}/{{account_id}}/sources') in mounted
    assert ('PATCH', f'{PREFIX}/{{account_id}}/sources') in mounted
    assert ('POST', f'{PREFIX}/{{account_id}}/sync') in mounted
    assert ('GET', f'{CALENDAR}/events') in mounted


def test_there_is_no_reconnect_route() -> None:
    assert not [p for _, p in _paths() if 'reconnect' in p]


def _app(route_class: type | None) -> TestClient:
    bare = FastAPI()
    small = APIRouter()
    extra: dict[str, Any] = {} if route_class is None else {'route_class_override': route_class}
    small.add_api_route(
        '/complete',
        routes.complete_google_sign_in,
        methods=['POST'],
        response_model=CalendarAccount,
        **extra,
    )
    bare.include_router(small)
    bare.dependency_overrides[get_db] = lambda: None
    return TestClient(bare)


def _too_long() -> dict[str, str]:
    return {'redirected_url': f'http://127.0.0.1:5184/?code={CANARY}&state=x' + 'a' * 4_100}


def test_without_the_guard_a_422_would_echo_the_address() -> None:
    answer = _app(None).post('/complete', json=_too_long())
    assert answer.status_code == 422
    assert CANARY in answer.text  # the control: this is what the guard removes


def test_the_guarded_route_answers_422_without_the_input() -> None:
    answer = _app(routes._NoEchoRoute).post('/complete', json=_too_long())
    assert answer.status_code == 422
    assert CANARY not in answer.text
    (problem,) = answer.json()['detail']
    assert problem['loc'] == ['body', 'redirected_url']
    assert set(problem) == {'type', 'loc', 'msg'}


def test_the_mounted_complete_route_is_the_guarded_one() -> None:
    (route,) = [r.original_route for r in api_routes(app) if r.path == f'{PREFIX}/google/complete']
    assert isinstance(route, routes._NoEchoRoute)


@pytest.mark.parametrize(
    'body', [{}, {'redirected_url': ''}, {'redirected_url': 'x', 'extra': CANARY}]
)
def test_other_bad_bodies_do_not_echo_either(body: dict[str, str]) -> None:
    answer = _app(routes._NoEchoRoute).post('/complete', json=body)
    assert answer.status_code == 422
    assert CANARY not in answer.text


def test_the_disconnect_takes_purge_and_dry_run() -> None:
    schema = full_openapi()['paths'][f'{PREFIX}/{{account_id}}'.replace('{project}', '{project}')][
        'delete'
    ]
    names = {p['name'] for p in schema['parameters']}
    assert {'purge', 'dry_run', 'account_id'} <= names

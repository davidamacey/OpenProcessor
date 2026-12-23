"""The POST routes that read and write nothing say so in the OpenAPI contract.

``x-op-read-only: true`` on an operation (FastAPI ``openapi_extra``) is the one place a route
declares it is a read with a structured body; the live browser tier's read-only guard lets a POST
through only when ``contracts/openapi/curation.json`` carries the flag on that path. The flag is on
exactly the routes in :data:`READ_ONLY_POSTS`; the preview writes no row is proved on a real
database in ``tests/db/test_export_preview_writes_nothing.py``.
"""

from __future__ import annotations

from typing import Any

import pytest


SCOPED = '/curation/projects/{project}'

READ_ONLY_POSTS = (
    f'{SCOPED}/export/yolo/preview',
    f'{SCOPED}/datasets/preview',
    f'{SCOPED}/ingest/bulk/preview',
    f'{SCOPED}/ingest/policy/preview',
    f'{SCOPED}/processing/preview',
    f'{SCOPED}/processing/video/preview',
    f'{SCOPED}/library/videos/analyse/preview',
    f'{SCOPED}/train/preflight',
    f'{SCOPED}/library/smart_albums/preview',
    f'{SCOPED}/library/cameras/clock_from_pair',
    f'{SCOPED}/library/automations/{{rule_id}}/preview',
    '/curation/projects/combine/preview',
)


TELEMETRY_POSTS = (f'{SCOPED}/library/photos/viewed',)


VISITOR_SESSION_POSTS = ('/curation/s/open',)


@pytest.fixture(scope='module')
def paths() -> dict[str, Any]:
    from _full_app import full_openapi

    return full_openapi()['paths']


def _flagged(paths: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (method.upper(), path)
        for path, operations in paths.items()
        for method, operation in operations.items()
        if isinstance(operation, dict) and operation.get('x-op-read-only') is True
    }


def test_the_flag_is_on_exactly_the_listed_post_routes(paths: dict[str, Any]) -> None:
    assert _flagged(paths) == {('POST', path) for path in READ_ONLY_POSTS}


@pytest.mark.parametrize('path', READ_ONLY_POSTS)
def test_every_listed_route_is_a_post_in_the_contract(paths: dict[str, Any], path: str) -> None:
    assert 'post' in paths[path]


def test_the_telemetry_flag_is_on_exactly_the_view_beacon(paths: dict[str, Any]) -> None:
    flagged = {
        (method.upper(), path)
        for path, operations in paths.items()
        for method, operation in operations.items()
        if isinstance(operation, dict) and operation.get('x-op-telemetry') is True
    }
    assert flagged == {('POST', path) for path in TELEMETRY_POSTS}
    assert not flagged & _flagged(paths), 'a route is a beacon or a read, never both'


def test_the_visitor_session_flag_is_on_exactly_the_share_link_handshake(
    paths: dict[str, Any],
) -> None:
    flagged = {
        (method.upper(), path)
        for path, operations in paths.items()
        for method, operation in operations.items()
        if isinstance(operation, dict) and operation.get('x-op-visitor-session') is True
    }
    assert flagged == {('POST', path) for path in VISITOR_SESSION_POSTS}
    assert not flagged & _flagged(paths), 'a handshake writes a session row: it is not a read'

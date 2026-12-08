"""Every ``shared`` and ``link`` route has its least role, and every role entry has its route (chapter 15
INTERFACE sections 5 and 12). Offline.

The two walks pass on an empty set today (no route lane has appended a route yet) and fail the moment a lane
adds a ``shared`` or ``link`` route without an entry in ``ROUTE_ROLES``, or an entry without a route.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from fastapi.routing import iter_route_contexts

from src.domain import share_roles
from src.domain.share_roles import PARTNER, ROUTE_ROLES, VISITOR, least_role, role_allows
from src.domain.share_words import CONTRIBUTOR, EDITOR, VIEWER
from src.main import app
from src.routers._access import ROUTE_ACCESS, route_class


if TYPE_CHECKING:
    from collections.abc import Mapping

SHARE_CLASSES = ('shared', 'link')


def _app_routes(application: FastAPI = app) -> set[tuple[str, str]]:
    found = set()
    for ctx in iter_route_contexts(application.routes):
        for method in sorted(getattr(ctx, 'methods', None) or ()):
            if ctx.path and method != 'HEAD' and route_class(method, ctx.path) in SHARE_CLASSES:
                found.add((method, ctx.path))
    return found


def unroled(
    routes: set[tuple[str, str]], roles: Mapping[tuple[str, str], str]
) -> list[tuple[str, str]]:
    return sorted(routes - set(roles))


def unrouted(
    routes: set[tuple[str, str]], roles: Mapping[tuple[str, str], str]
) -> list[tuple[str, str]]:
    return sorted(set(roles) - routes)


def test_every_shared_and_link_route_has_a_role_and_every_role_has_a_route() -> None:
    routes = _app_routes()
    assert unroled(routes, ROUTE_ROLES) == []
    assert unrouted(routes, ROUTE_ROLES) == []


def test_the_walk_of_the_app_fails_for_a_link_route_added_without_a_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = FastAPI()

    @probe.get('/probe/{link_id}')
    def read_probe(link_id: str) -> str:
        return link_id

    monkeypatch.setitem(ROUTE_ACCESS, ('GET', '/probe/{link_id}'), 'link')
    routes = _app_routes(probe)
    assert routes == {('GET', '/probe/{link_id}')}
    assert unroled(routes, ROUTE_ROLES) == [('GET', '/probe/{link_id}')]
    roles = {**ROUTE_ROLES, ('GET', '/probe/{link_id}'): VISITOR}
    assert unroled(routes, roles) == []


def test_the_walk_finds_a_route_with_no_role_and_a_role_with_no_route() -> None:
    routes = {('GET', '/curation/s/{link_id}'), ('DELETE', '/curation/shared/albums/{share_id}')}
    roles = {('GET', '/curation/s/{link_id}'): VISITOR, ('GET', '/curation/shared/gone'): VIEWER}
    assert unroled(routes, roles) == [('DELETE', '/curation/shared/albums/{share_id}')]
    assert unrouted(routes, roles) == [('GET', '/curation/shared/gone')]


def test_every_role_of_the_table_is_a_known_role() -> None:
    assert set(ROUTE_ROLES.values()) <= {VIEWER, CONTRIBUTOR, EDITOR, VISITOR, PARTNER}


@pytest.mark.parametrize(
    ('have', 'least', 'allowed'),
    [
        (VIEWER, VIEWER, True),
        (CONTRIBUTOR, VIEWER, True),
        (EDITOR, CONTRIBUTOR, True),
        (EDITOR, EDITOR, True),
        (VIEWER, CONTRIBUTOR, False),
        (VIEWER, EDITOR, False),
        (CONTRIBUTOR, EDITOR, False),
        (VISITOR, VISITOR, True),
        (PARTNER, PARTNER, True),
        (VISITOR, VIEWER, False),  # a visitor holds no album role
        (PARTNER, VIEWER, False),
        (EDITOR, VISITOR, False),  # an album role is not a visitor's
        (EDITOR, PARTNER, False),
        (VISITOR, PARTNER, False),
        ('owner', VIEWER, False),
        ('', VIEWER, False),
        (VIEWER, 'unknown', False),
        ('unknown', 'unknown', False),
    ],
)
def test_a_role_holds_what_it_holds_and_nothing_else(have: str, least: str, allowed: bool) -> None:
    assert role_allows(have, least) is allowed


def test_a_route_with_no_entry_has_no_least_role_and_head_reads_as_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert least_role('GET', '/curation/s/{link_id}/no-such-route') is None
    monkeypatch.setattr(
        share_roles, 'ROUTE_ROLES', {('GET', '/curation/s/{link_id}/no-such-route'): VISITOR}
    )
    assert least_role('HEAD', '/curation/s/{link_id}/no-such-route') == VISITOR
    assert least_role('POST', '/curation/s/{link_id}/no-such-route') is None

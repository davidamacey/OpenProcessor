"""``GET {P}/clusters/{cluster_uid}``: route order. The card, its 404 and its 409 are in
``test_cluster_cards.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from curation._cluster_cards_helpers import Record, card_row, curation_client, uid


if TYPE_CHECKING:
    import pytest


URL = '/curation/projects/default'


def test_the_literal_routes_still_win_over_the_uid_route(monkeypatch: pytest.MonkeyPatch) -> None:
    client = curation_client(monkeypatch, Record([card_row(1, 3)]))
    body = client.get(f'{URL}/clusters/representatives').json()
    assert list(body['clusters']) == [str(uid(1))]


def test_the_literal_partition_routes_are_registered_before_the_uid_route() -> None:
    from fastapi.routing import APIRoute
    from starlette.routing import Match

    from src.routers.curation import router

    def first(path: str) -> str:
        scope = {'type': 'http', 'path': path, 'method': 'GET'}
        for route in router.routes:
            if isinstance(route, APIRoute) and route.matches(scope)[0] == Match.FULL:
                return route.path
        raise AssertionError(path)

    assert first('/clusters/partitions') == '/clusters/partitions'
    assert first('/clusters/representatives') == '/clusters/representatives'
    assert first(f'/clusters/{uid(1)}') == '/clusters/{cluster_uid}'

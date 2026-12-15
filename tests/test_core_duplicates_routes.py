"""``/query/duplicates`` on the core library: the wire is kept, a group is the lineage uuid, a page
is a keyset walk, and a run of the other encoder's space is not served."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.db.repos import near_dup as repo
from src.routers.core_binding import bind_core
from src.services import core_duplicates
from tests._fake_args import fake_session


GROUP = uuid.UUID(int=77)


@pytest.fixture
def client() -> Iterator[TestClient]:
    from src.main import app

    async def no_session() -> None:
        return None

    app.dependency_overrides[bind_core] = lambda: None
    app.dependency_overrides[get_db] = no_session
    yield TestClient(app, raise_server_exceptions=False)
    for dep in (bind_core, get_db):
        app.dependency_overrides.pop(dep, None)


def test_the_list_keeps_its_wire(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[int, int, int]] = []

    async def groups(_s: object, page: int, size: int, min_size: int) -> list[Any]:
        seen.append((page, size, min_size))
        return [core_duplicates.GroupView(str(GROUP), 'img-1', '/p/1.jpg', 4)]

    async def stats(_s: object) -> core_duplicates.DuplicateStats:
        return core_duplicates.DuplicateStats(100, 9, 3)

    monkeypatch.setattr(core_duplicates, 'groups', groups)
    monkeypatch.setattr(core_duplicates, 'stats', stats)
    body = client.get('/query/duplicates', params={'page': 2, 'size': 10, 'min_size': 3}).json()
    assert seen == [(2, 10, 3)]
    assert body['total_groups'] == 3
    assert body['total_duplicates'] == 9
    assert body['groups'] == [
        {
            'group_id': str(GROUP),
            'primary_image_id': 'img-1',
            'primary_image_path': '/p/1.jpg',
            'member_count': 4,
        }
    ]


def test_stats_count_the_ungrouped_images(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stats(_s: object) -> core_duplicates.DuplicateStats:
        return core_duplicates.DuplicateStats(100, 9, 3)

    monkeypatch.setattr(core_duplicates, 'stats', stats)
    body = client.get('/query/duplicates/stats').json()
    assert (body['total_images'], body['grouped_images'], body['ungrouped_images']) == (100, 9, 91)
    assert (body['duplicate_groups'], body['average_group_size']) == (3, 3.0)


def test_an_unknown_group_keeps_the_not_found_status(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def members(_s: object, _g: str) -> None:
        return None

    monkeypatch.setattr(core_duplicates, 'group_members', members)
    body = client.get('/query/duplicates/not-a-group').json()
    assert body['status'] == 'not_found'
    assert body['member_count'] == 0


def test_a_page_past_the_depth_cap_is_a_400(client: TestClient) -> None:
    assert client.get('/query/duplicates', params={'page': 101, 'size': 100}).status_code == 400


def _run(space: str) -> repo.RunRow:
    when = dt.datetime(2026, 11, 23, tzinfo=dt.UTC)
    return repo.RunRow(
        uuid.UUID(int=1), uuid.UUID(int=2), 'image', 'full', 'current', space, None, None, {},
        50, 3, 0, 9, 4, 0, 0, 'nd-1', when, when,
    )  # fmt: skip


@pytest.mark.parametrize(('stored', 'served'), [('pe@abc:f', True), ('mobileclip@abc:f', False)])
def test_a_run_of_the_other_encoder_space_is_not_served(
    monkeypatch: pytest.MonkeyPatch, stored: str, served: bool
) -> None:
    class Space:
        space_key = 'pe@abc:f'

    async def space(_target: object) -> Space:
        return Space()

    async def current(*_a: object) -> repo.RunRow:
        return _run(stored)

    monkeypatch.setattr(core_duplicates, 'embedding_space', space)
    monkeypatch.setattr(repo, 'current_run', current)
    run = asyncio.run(core_duplicates._current_run(fake_session(), uuid.UUID(int=3)))
    assert (run is not None) is served

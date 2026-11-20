"""``GET /stats/classes?sort=``: the server orders the class rows and serves the orders it
accepts (``sort_options``), plus the held-out test count the Export table sorts by."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.services.curation.class_counts import ClassCounts


async def _no_session() -> AsyncIterator[None]:
    yield None


pytest_plugins = ['_records_world']

BASE = '/curation/projects/default'
BUCKETS = [
    # key, total, validated, holdout, excluded
    (1, 10, 8, 1, 0),
    (2, 900, 800, 5, 0),
    (3, 20, 4, 0, 1),
]
NAMES = {1: 'bus', 2: 'Apple', 3: 'cat'}
TEST_COUNTS = {1: 4, 2: 1, 3: 9}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    counts = ClassCounts(
        count={k: n for k, n, *_ in BUCKETS},
        validated={k: v for k, _, v, *_ in BUCKETS},
        validated_test_holdout={k: h for k, _, _, h, _ in BUCKETS},
        validated_excluded={k: x for k, *_, x in BUCKETS},
        holdout=TEST_COUNTS,
    )
    monkeypatch.setattr(
        'src.services.curation.stats_classes.read_class_counts', AsyncMock(return_value=counts)
    )
    monkeypatch.setattr(
        'src.services.curation.stats_classes.current_project_id', lambda: uuid.uuid4()
    )
    registry = SimpleNamespace(
        snapshot=AsyncMock(
            return_value=SimpleNamespace(
                classes=[
                    SimpleNamespace(class_id=k, class_name=name, deprecated=False)
                    for k, name in NAMES.items()
                ]
            )
        )
    )
    monkeypatch.setattr('src.routers.curation.stats.get_class_registry', lambda: registry)
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = _no_session
    return TestClient(app)


def _ids(client: TestClient, sort: str | None) -> list[int]:
    r = client.get(BASE + '/stats/classes', params={'sort': sort} if sort else {})
    assert r.status_code == 200, r.text
    return [c['class_id'] for c in r.json()['classes']]


@pytest.mark.parametrize(
    ('sort', 'expected'),
    [
        (None, [1, 2, 3]),
        ('class_name', [2, 1, 3]),
        ('count', [2, 3, 1]),
        ('class_name:asc', [2, 1, 3]),
        ('class_id:desc', [3, 2, 1]),
        ('count:desc', [2, 3, 1]),
        ('validated_count:asc', [3, 1, 2]),
        ('trainable:desc', [2, 1, 3]),
        ('aug_target:asc', [1, 3, 2]),
        ('trainable_gap:desc', [3, 1, 2]),
        ('test_count:desc', [3, 1, 2]),
    ],
)
def test_the_rows_come_back_in_the_asked_order(
    client: TestClient, sort: str | None, expected: list[int]
) -> None:
    assert _ids(client, sort) == expected


def test_it_serves_the_orders_it_accepts_and_the_one_applied(client: TestClient) -> None:
    body = client.get(BASE + '/stats/classes', params={'sort': 'test_count:asc'}).json()
    assert body['sort_applied'] == 'test_count:asc'
    served = {o['id'] for o in body['sort_options']}
    assert {'class_name:asc', 'test_count:desc', 'trainable_gap:desc'} <= served
    for option in body['sort_options']:
        assert _ids(client, option['id'])


def test_a_row_carries_its_held_out_test_count(client: TestClient) -> None:
    rows = {c['class_id']: c for c in client.get(BASE + '/stats/classes').json()['classes']}
    assert (rows[3]['test_count'], rows[3]['test_deficient']) == (9, False)
    assert (rows[2]['test_count'], rows[2]['test_deficient']) == (1, True)


@pytest.mark.parametrize('sort', ['nope:asc', 'count:sideways'])
def test_an_unknown_sort_is_a_400(client: TestClient, sort: str) -> None:
    r = client.get(BASE + '/stats/classes', params={'sort': sort})
    assert r.status_code == 400, r.text
    assert 'sort' in r.json()['detail']

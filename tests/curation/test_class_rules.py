"""Class-registry rules the backend enforces and serves.

- Class names match ``^[a-z0-9_]+$`` on create and rename (422 otherwise).
- Hotkeys: one character, not reserved, unique among active classes — on
  create as well as update. ``GET /classes`` serves ``reserved_hotkeys``.
- ``POST /classes/merge?dry_run=true`` reports what a merge would do
  without doing it.
- Class entries carry ``added_at`` from the registry.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from _class_registry_fake import InMemoryRegistry
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation._keymap_expectations import DEFAULT_RESERVED_HOTKEYS
from src.services.curation.keymap import reserved_hotkeys


def _entry(registry: InMemoryRegistry, class_id: int) -> Any:
    entry = registry.get(class_id)
    assert entry is not None
    return entry


@pytest.fixture
def registry(tmp_path: Any) -> InMemoryRegistry:
    reg = InMemoryRegistry()
    reg.add('sedan', group='vehicle')
    reg.add('suv', group='vehicle')
    return reg


@pytest.fixture
def fake_os() -> AsyncMock:
    fake = AsyncMock()
    fake.search = AsyncMock(return_value={'aggregations': {}})
    fake.count = AsyncMock(return_value={'count': 0})
    from opensearchpy.exceptions import NotFoundError

    fake.get = AsyncMock(side_effect=NotFoundError('not found'))
    fake.update = AsyncMock(return_value={})
    fake.index = AsyncMock(return_value={})
    return fake


@pytest.fixture
def merge_counts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    """``class_counts`` of the merge route (holdout, relabel, validated), read from the record in
    production; a test sets ``merge_counts[0]``."""
    counts = [(0, 0, 0)]

    async def class_counts(_session: Any, _class_id: int) -> tuple[int, int, int]:
        return counts[0]

    monkeypatch.setattr('src.routers.curation.classes_merge.class_counts', class_counts)
    return counts


@pytest.fixture
def client(
    registry: InMemoryRegistry,
    fake_os: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    merge_counts: list[tuple[int, int, int]],
):
    monkeypatch.setattr('src.routers.curation.get_class_registry', lambda: registry)
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os

    async def no_session() -> Any:
        yield None

    app.dependency_overrides[get_db] = no_session
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize('name', ['', '!!!'])
def test_create_rejects_names_with_no_letter_or_digit(
    client: TestClient, registry: InMemoryRegistry, name: str
) -> None:
    r = client.post('/curation/projects/default/classes', json={'name': name})
    assert r.status_code == 422, r.text
    assert len(registry.load().classes) == 2


@pytest.mark.parametrize(
    ('typed', 'slug'),
    [
        ('Pickup Truck', 'pickup_truck'),
        ('pickup-truck', 'pickup_truck'),
        ('Box Truck', 'box_truck'),
    ],
)
def test_create_stores_a_typed_name_as_its_slug(
    client: TestClient, registry: InMemoryRegistry, typed: str, slug: str
) -> None:
    r = client.post('/curation/projects/default/classes', json={'name': typed})
    assert r.status_code == 201, r.text
    assert r.json()['class_name'] == slug
    assert registry.load().classes[-1].class_name == slug


def test_rename_rejects_non_slug_names(client: TestClient, registry: InMemoryRegistry) -> None:
    r = client.put('/curation/projects/default/classes/0', json={'name': 'Sedan Car'})
    assert r.status_code == 422, r.text
    assert _entry(registry, 0).class_name == 'sedan'


def test_create_and_rename_accept_slug_names(client: TestClient) -> None:
    assert (
        client.post('/curation/projects/default/classes', json={'name': 'box_truck2'}).status_code
        == 201
    )
    assert (
        client.put('/curation/projects/default/classes/0', json={'name': 'sedan_car'}).status_code
        == 200
    )


def test_create_with_hotkey(client: TestClient, registry: InMemoryRegistry) -> None:
    r = client.post(
        '/curation/projects/default/classes', json={'name': 'van', 'hotkey_letter': 'K'}
    )
    assert r.status_code == 201, r.text
    assert _entry(registry, r.json()['class_id']).hotkey_letter == 'k'


@pytest.mark.parametrize('letter', ['d', '/', 'b'])
def test_create_rejects_reserved_hotkey_without_creating(
    client: TestClient, registry: InMemoryRegistry, letter: str
) -> None:
    r = client.post(
        '/curation/projects/default/classes', json={'name': 'van', 'hotkey_letter': letter}
    )
    assert r.status_code == 422, r.text
    assert len(registry.load().classes) == 2


def test_create_rejects_duplicate_hotkey(client: TestClient, registry: InMemoryRegistry) -> None:
    assert (
        client.put('/curation/projects/default/classes/0', json={'hotkey_letter': 's'}).status_code
        == 200
    )
    r = client.post(
        '/curation/projects/default/classes', json={'name': 'van', 'hotkey_letter': 's'}
    )
    assert r.status_code == 409, r.text
    assert len(registry.load().classes) == 2


def test_list_serves_reserved_hotkeys_and_added_at(client: TestClient) -> None:
    body = client.get('/curation/projects/default/classes').json()
    assert body['reserved_hotkeys'] == sorted(DEFAULT_RESERVED_HOTKEYS)
    assert body['reserved_hotkeys'] == reserved_hotkeys({})
    assert all(c['added_at'] for c in body['classes'])


def test_merge_dry_run_reports_counts_without_writing(
    client: TestClient,
    registry: InMemoryRegistry,
    fake_os: AsyncMock,
    merge_counts: list[tuple[int, int, int]],
) -> None:
    merge_counts[0] = (2, 40, 7)
    r = client.post(
        '/curation/projects/default/classes/merge?dry_run=true',
        json={'source_id': 1, 'target_id': 0},
    )
    assert r.status_code == 200, r.text
    assert r.json() == {
        'dry_run': True,
        'source_id': 1,
        'target_id': 0,
        'would_relabel': 40,
        'validations_carried_over': 7,
        'holdout_blocking': 2,
        'blocked': True,
    }
    assert not _entry(registry, 1).deprecated
    fake_os.update_by_query.assert_not_called()


def test_merge_dry_run_unknown_class_is_400(client: TestClient) -> None:
    r = client.post(
        '/curation/projects/default/classes/merge?dry_run=true',
        json={'source_id': 9, 'target_id': 0},
    )
    assert r.status_code == 400

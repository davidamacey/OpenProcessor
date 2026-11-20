"""Tests for `src/routers/curation/classes*.py`.

Server-side reserved-hotkey guard on class create/update. The backend
owns the reserved set and serves it on `GET /classes`.

We mount the shared curation `router` (all sub-modules register onto
one `APIRouter`, see `src/routers/curation/_common.py`) on a minimal
FastAPI app and back `get_class_registry()` with a real `InMemoryRegistry`
pointed at a tmp-path JSON file, seeded via `add_class`, so the tests
exercise the real load -> mutate -> atomic-write path rather than a mock.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _class_registry_fake import InMemoryRegistry, serve_class_counts
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation._keymap_expectations import DEFAULT_RESERVED_HOTKEYS
from src.services.curation.class_counts import ClassCounts
from src.services.curation.keymap import reserved_hotkeys


@pytest.fixture
def registry(tmp_path: Any) -> InMemoryRegistry:
    reg = InMemoryRegistry()
    reg.add('sedan', group='vehicle')
    reg.add('suv', group='vehicle')
    return reg


@pytest.fixture
def fake_opensearch() -> AsyncMock:
    """Minimal stub for `list_classes`'s aggregation + region-count queries."""
    fake = AsyncMock()
    fake.search = AsyncMock(return_value={'aggregations': {}})
    fake.count = AsyncMock(return_value={'count': 0})
    from opensearchpy.exceptions import NotFoundError

    fake.get = AsyncMock(side_effect=NotFoundError('not found'))
    fake.update = AsyncMock(return_value={})
    fake.index = AsyncMock(return_value={})
    return fake


@pytest.fixture
def item_counts() -> dict[str, ClassCounts]:
    """What the item summary says per class; tests set ``item_counts['value']``."""
    return {'value': ClassCounts()}


@pytest.fixture
def app_client(
    registry: InMemoryRegistry,
    fake_opensearch: AsyncMock,
    item_counts: dict[str, ClassCounts],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr('src.routers.curation.get_class_registry', lambda: registry)

    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_opensearch
    serve_class_counts(app, monkeypatch, lambda: (0, 0, 0), lambda: item_counts['value'])

    with TestClient(app) as client:
        yield client


# =============================================================================
# Reserved-hotkey rejection (PUT /curation/classes/{id})
# =============================================================================


@pytest.mark.parametrize('letter', sorted(DEFAULT_RESERVED_HOTKEYS))
def test_put_class_rejects_reserved_hotkey(
    app_client: TestClient, registry: InMemoryRegistry, letter: str
) -> None:
    class_id = registry.load().classes[0].class_id
    resp = app_client.put(
        f'/curation/projects/default/classes/{class_id}', json={'hotkey_letter': letter}
    )
    assert resp.status_code == 422, resp.text
    # Not persisted.
    entry = registry.get(class_id)
    assert entry is not None
    assert entry.hotkey_letter is None


def test_put_class_accepts_nonreserved_hotkey(
    app_client: TestClient, registry: InMemoryRegistry
) -> None:
    class_id = registry.load().classes[0].class_id
    resp = app_client.put(
        f'/curation/projects/default/classes/{class_id}', json={'hotkey_letter': 's'}
    )
    assert resp.status_code == 200, resp.text
    entry = registry.get(class_id)
    assert entry is not None
    assert entry.hotkey_letter == 's'


def test_reserved_set_covers_every_single_key_labeler_action() -> None:
    """The derived default equals the legacy hardcoded set plus
    'y'/'r' (per-box accept/reject) and the overlay's backtick."""
    assert set(reserved_hotkeys({})) == DEFAULT_RESERVED_HOTKEYS


# =============================================================================
# GET /curation/classes/{id} (contract audit: MISSING row)
# =============================================================================


def test_get_class_returns_the_same_entry_as_the_list(app_client: TestClient) -> None:
    listed = app_client.get('/curation/projects/default/classes').json()['classes']
    target = listed[1]
    resp = app_client.get(f'/curation/projects/default/classes/{target["class_id"]}')
    assert resp.status_code == 200, resp.text
    assert resp.json() == target


def test_get_class_unknown_id_is_404(app_client: TestClient) -> None:
    assert app_client.get('/curation/projects/default/classes/9999').status_code == 404


# =============================================================================
# ``merged_into`` wire exposure. RegistryClassEntry has tracked this since
# the merge feature shipped (POST /classes/merge sets it on the deprecated
# source class), but GET /classes never served it -- the frontend had no
# way to render "-> merged into X" without a second per-class round trip.
# =============================================================================


def test_list_classes_exposes_merged_into_for_a_merged_class(
    app_client: TestClient, registry: InMemoryRegistry, item_counts: dict[str, ClassCounts]
) -> None:
    listed = app_client.get('/curation/projects/default/classes').json()['classes']
    by_id = {c['class_id']: c for c in listed}
    source_id, target_id = min(by_id), max(by_id)

    # The merge is a queued job (tests/families_b/test_class_merge_job.py); the job's registry
    # half is what the class list serves, and the source still holds items until the job moves them.
    asyncio.run(registry.merge_class(source_id, target_id))
    item_counts['value'] = ClassCounts(count={source_id: 2})

    listed_after = app_client.get('/curation/projects/default/classes').json()['classes']
    by_id_after = {c['class_id']: c for c in listed_after}
    assert by_id_after[source_id]['merged_into'] == target_id
    assert by_id_after[target_id]['merged_into'] is None


def test_list_classes_leaves_out_a_merged_class_that_holds_no_items(
    app_client: TestClient, registry: InMemoryRegistry
) -> None:
    listed = app_client.get('/curation/projects/default/classes').json()['classes']
    source_id, target_id = min(c['class_id'] for c in listed), max(c['class_id'] for c in listed)

    asyncio.run(registry.merge_class(source_id, target_id))

    after = app_client.get('/curation/projects/default/classes').json()['classes']
    assert [c['class_id'] for c in after] == [target_id]
    assert app_client.get(f'/curation/projects/default/classes/{source_id}').status_code == 404


def test_list_classes_merged_into_is_null_for_an_unmerged_class(
    app_client: TestClient,
) -> None:
    listed = app_client.get('/curation/projects/default/classes').json()['classes']
    assert all(c['merged_into'] is None for c in listed)


# =============================================================================
# Region-class ``kind`` marking. This used to override
# sample_count/validated_count/cluster_size with the region inventory
# total, which made a region slot look like an item
# class with thousands of validated crops -- inflating /train's class
# picker and /export's per-class table. Region classes are now only
# flagged via ``kind='region'``; their item counts stay the real (usually
# zero) class-aggregation numbers so item-count consumers aren't fooled.
# =============================================================================


def test_region_class_is_marked_kind_region_and_keeps_real_item_counts(
    app_client: TestClient,
    registry: InMemoryRegistry,
    fake_opensearch: AsyncMock,
    reference_region_profile: None,
) -> None:
    """The example license_plate profile is active (region_class_name=
    'license_plate'); a registry class of that name is marked
    kind='region' but its sample_count/validated_count are
    NOT overridden with the region inventory total -- they stay whatever
    the class aggregation reported (0 here, since no item doc
    has that class_id)."""
    registry.add('license_plate', group='region')
    fake_opensearch.count = AsyncMock(side_effect=[{'count': 7}, {'count': 3}])

    resp = app_client.get('/curation/projects/default/classes')
    assert resp.status_code == 200, resp.text
    entry = next(c for c in resp.json()['classes'] if c['class_name'] == 'license_plate')
    assert entry['kind'] == 'region'
    assert entry['sample_count'] == 0
    assert entry['validated_count'] == 0
    assert 'cluster_size' not in entry


def test_non_region_class_is_marked_kind_item(
    app_client: TestClient,
    fake_opensearch: AsyncMock,
    reference_region_profile: None,
) -> None:
    resp = app_client.get('/curation/projects/default/classes')
    assert resp.status_code == 200, resp.text
    for entry in resp.json()['classes']:
        assert entry['kind'] == 'item'


def test_region_class_kind_marking_is_a_noop_without_an_active_profile(
    app_client: TestClient,
    registry: InMemoryRegistry,
    fake_opensearch: AsyncMock,
) -> None:
    """No region profile configured -- a class happening to be named
    'license_plate' must NOT be marked kind='region' (it isn't hardcoded
    to that literal)."""
    registry.add('license_plate', group='vehicle')

    resp = app_client.get('/curation/projects/default/classes')
    assert resp.status_code == 200, resp.text
    entry = next(c for c in resp.json()['classes'] if c['class_name'] == 'license_plate')
    assert entry['kind'] == 'item'
    assert entry['sample_count'] == 0
    assert entry['validated_count'] == 0


def test_a_region_group_class_stays_region_without_an_active_profile(
    app_client: TestClient,
    registry: InMemoryRegistry,
    fake_opensearch: AsyncMock,
) -> None:
    """The stored group keeps the kind stable across processes and after the
    profile is deactivated."""
    registry.add('wheel', group='region')

    resp = app_client.get('/curation/projects/default/classes')
    entry = next(c for c in resp.json()['classes'] if c['class_name'] == 'wheel')
    assert entry['kind'] == 'region'


def test_region_class_kind_marking_uses_a_differently_named_profiles_region_class(
    app_client: TestClient,
    registry: InMemoryRegistry,
    fake_opensearch: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deployment with a different region_class_name marks THAT class,
    not 'license_plate' -- proves the lookup isn't secretly hardcoded to
    the example's name."""
    from src.services.detection import profile_registry

    monkeypatch.setenv(f'{profile_registry.REGION_DETECTION_ENV_PREFIX}NAME', 'widget')
    monkeypatch.setenv(
        f'{profile_registry.REGION_DETECTION_ENV_PREFIX}REGION_CLASS_NAME', 'widget_label'
    )
    profile_registry._reset_registry_for_tests()
    try:
        registry.add('widget_label', group='region')

        resp = app_client.get('/curation/projects/default/classes')
        assert resp.status_code == 200, resp.text
        entry = next(c for c in resp.json()['classes'] if c['class_name'] == 'widget_label')
        assert entry['kind'] == 'region'
    finally:
        profile_registry._reset_registry_for_tests()


# =============================================================================
# ``POST /classes/merge?dry_run=true``: the counts come from the summary, not a search index.
# =============================================================================

MERGE_URL = '/curation/projects/default/classes/merge'


@pytest.fixture
def merge_app(registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch):
    """``(client, asked, counts)``: the app with its summary read answered by ``counts['value']``;
    ``asked`` lists the class ids the route read, and no search client is wired at all."""
    monkeypatch.setattr('src.routers.curation.get_class_registry', lambda: registry)
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    counts = {'value': (0, 0, 0)}
    asked = serve_class_counts(app, monkeypatch, lambda: counts['value'])
    with TestClient(app) as client:
        yield client, asked, counts


def test_the_dry_run_serves_the_summary_counts_of_the_source_class(merge_app) -> None:
    client, asked, counts = merge_app
    counts['value'] = (0, 7, 3)  # holdout, relabel, validated

    resp = client.post(MERGE_URL, params={'dry_run': 'true'}, json={'source_id': 0, 'target_id': 1})

    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        'dry_run': True,
        'source_id': 0,
        'target_id': 1,
        'would_relabel': 7,
        'validations_carried_over': 3,
        'holdout_blocking': 0,
        'blocked': False,
    }
    assert asked == [0]


def test_a_source_class_with_frozen_holdout_items_is_refused_with_409(merge_app) -> None:
    client, _asked, counts = merge_app
    counts['value'] = (2, 5, 1)

    resp = client.post(MERGE_URL, json={'source_id': 0, 'target_id': 1})

    assert resp.status_code == 409, resp.text
    assert '2 frozen test_holdout' in resp.json()['detail']


def test_a_merge_into_a_deprecated_class_is_refused(merge_app, registry: InMemoryRegistry) -> None:
    client, _asked, _counts = merge_app
    registry.deprecate(1, True)

    resp = client.post(MERGE_URL, json={'source_id': 0, 'target_id': 1})

    assert resp.status_code == 400, resp.text
    assert 'deprecated' in resp.json()['detail']

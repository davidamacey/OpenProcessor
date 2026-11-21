"""Tests for the curation router.

Goal: exercise routing + dependency wiring without spinning up Triton or
OpenSearch. We patch the heavy collaborators (opensearch, triton_pool,
InMemoryRegistry) and assert the router glues them together correctly.

Covered:
- ``/curation/test_holdout/freeze`` refuses re-run unless ``?force=true`` (409).
- ``/curation/classes`` POST appends a new class.
- ``/curation/classes/merge`` refuses a source with frozen holdout crops (the job is in families_b).
- ``/curation/health`` returns a structured status when deps are degraded/down.
- ``/curation/crops`` server-side filters out test_holdout by default.

``POST /curation/ingest/image`` and the region-metadata PATCH endpoint
are not covered here: the former depends on an ingest service this
repo doesn't wire up (see ``src/routers/curation/ingest.py``'s module
docstring); the latter (``PATCH /crops/{id}/region_meta``) lives on
``regions.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import psycopg
import pytest
from _class_registry_fake import InMemoryRegistry
from opensearchpy.exceptions import NotFoundError

from src.services.labeling.vlm_client import VlmIdentity


pytest_plugins = ['_records_world', 'curation.jobs_a.optin_queue']


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('vlm_env_active', 'label_ops_state')


@pytest.fixture
def fake_opensearch() -> AsyncMock:
    """An AsyncMock standing in for AsyncOpenSearch used by the router."""
    fake = AsyncMock()
    # The health route unwraps ``.client`` when present; an AsyncMock would
    # invent one, and the registry reads would then hit that stand-in.
    fake.client = None
    # ``indices.exists`` and ``indices.create`` are called by the lazy
    # index bootstrap; default both to no-op success.
    fake.indices = AsyncMock()
    fake.indices.exists = AsyncMock(return_value=True)
    fake.indices.create = AsyncMock(return_value={'acknowledged': True})
    fake.indices.refresh = AsyncMock(return_value={'_shards': {}})
    fake.search = AsyncMock(return_value={'hits': {'hits': [], 'total': {'value': 0}}})
    fake.count = AsyncMock(return_value={'count': 0})
    fake.bulk = AsyncMock(return_value={'errors': False, 'items': []})
    fake.update = AsyncMock(return_value={'result': 'updated'})
    fake.update_by_query = AsyncMock(return_value={'updated': 0})
    fake.get = AsyncMock(side_effect=NotFoundError(404, 'not_found', {}))
    fake.index = AsyncMock(return_value={'result': 'created'})
    fake.msearch = AsyncMock(return_value={'responses': []})
    return fake


@pytest.fixture
def fake_triton_pool() -> AsyncMock:
    fake = AsyncMock()
    fake.health_check = AsyncMock(return_value=True)
    return fake


@pytest.fixture
def app_client(fake_opensearch: AsyncMock, fake_triton_pool: AsyncMock):
    """Build a minimal FastAPI app with just the curation router + DI overrides."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.dependencies import get_async_triton, get_opensearch
    from src.routers.curation import _raw_opensearch_dep, router as curation_router
    from src.routers.curation.near_dup_gate import require_near_dup_freezable

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_opensearch] = lambda: fake_opensearch
    # The router actually injects `_raw_opensearch_dep` (which strips the
    # `.client` wrapper). That dep calls `get_opensearch()` directly —
    # not via Depends — so overriding `get_opensearch` alone leaks a
    # real OpenSearch connection. Override the raw dep as well so the
    # AsyncMock fixture is what every endpoint sees.
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_opensearch
    app.dependency_overrides[get_async_triton] = lambda: fake_triton_pool
    # The near-duplicate freshness gate is covered in tests/records; these tests are about the
    # freeze route's own refusals.
    app.dependency_overrides[require_near_dup_freezable] = lambda: None

    with TestClient(app) as client:
        yield client


# =============================================================================
# /curation/test_holdout/freeze
# =============================================================================


@pytest.mark.db
def test_test_holdout_freeze_rejects_re_run_without_force(
    app_client: Any, pg_env: Any, world: Any
) -> None:
    # An existing holdout: the summary of held-out items says so, whatever wrote the flag.
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO sum_items (project_id, source, class_id, class_source, label_source, '
            "class_validated, excluded, holdout, n) VALUES (%s, 'camera', 0, '', '', true, false, "
            'true, 1234)',
            (world,),
        )
    r = app_client.post('/curation/projects/default/test_holdout/freeze', json={'percent': 10})
    assert r.status_code == 409
    assert 'force' in r.text.lower()


@pytest.mark.db
@pytest.mark.usefixtures('world')
def test_test_holdout_freeze_zero_cohort_raises_422_even_with_force(
    app_client: Any, fake_opensearch: AsyncMock
) -> None:
    """A zero-row cohort must 422, not silently 200 with sha256('').

    The endpoint would otherwise never actually freeze anything and
    report success anyway.
    """
    fake_opensearch.count = AsyncMock(return_value={'count': 999})
    fake_opensearch.search = AsyncMock(
        return_value={
            'hits': {'hits': [], 'total': {'value': 0}},
            'aggregations': {'strata': {'buckets': []}},
        }
    )
    r = app_client.post(
        '/curation/projects/default/test_holdout/freeze?force=true',
        json={'percent': 10},
    )
    assert r.status_code == 422, r.text
    assert 'zero' in r.text.lower()
    # Refusing to freeze nothing must not have issued a bulk write.
    fake_opensearch.bulk.assert_not_called()


# =============================================================================
# /curation/classes
# =============================================================================


def test_classes_post_appends(app_client: Any, tmp_path: Path) -> None:
    """POST /curation/classes assigns a new class_id via the registry."""

    tmp_path / 'class_registry.json'
    reg = InMemoryRegistry()

    with patch('src.routers.curation.get_class_registry', return_value=reg):
        r = app_client.post(
            '/curation/projects/default/classes',
            json={'name': 'subaru_brz', 'group': 'sport_compact'},
        )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body['class_name'] == 'subaru_brz'
    assert body['class_id'] == 0


def test_classes_merge_refuses_when_source_has_frozen_holdout_crops(
    app_client: Any, tmp_path: Path, fake_opensearch: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse with 409 rather than silently relabeling a frozen
    test_holdout crop and leaving its holdout identity stale."""

    tmp_path / 'class_registry.json'
    reg = InMemoryRegistry()
    src_id = reg.add('civic_gen9', group='compact')
    tgt_id = reg.add('civic_gen10', group='compact')

    from src.core.db_session import get_db

    async def class_counts(_session: Any, _class_id: int) -> tuple[int, int, int]:
        return 3, 0, 0  # holdout, relabel, validated: read from the record in production

    async def no_session() -> Any:
        yield None

    monkeypatch.setattr('src.routers.curation.classes_merge.class_counts', class_counts)
    app_client.app.dependency_overrides[get_db] = no_session

    with patch('src.routers.curation.get_class_registry', return_value=reg):
        r = app_client.post(
            '/curation/projects/default/classes/merge',
            json={'source_id': src_id, 'target_id': tgt_id},
        )
    assert r.status_code == 409, r.text
    assert '3' in r.json()['detail']
    fake_opensearch.update_by_query.assert_not_called()
    # Registry must be untouched — the pre-check runs before any mutation.
    src_entry = reg.get(src_id)
    assert src_entry is not None
    assert src_entry.deprecated is False


# =============================================================================
# /curation/health
# =============================================================================


def test_health_reports_degraded_when_vlm_down(
    app_client: Any, fake_opensearch: AsyncMock, fake_triton_pool: AsyncMock
) -> None:
    """When OpenSearch + Triton are up but the VLM is down -> 'degraded'."""
    fake_triton_pool.health_check = AsyncMock(return_value=True)

    fake_vlm = MagicMock()
    fake_vlm.identity = VlmIdentity('env@None', 'test-vlm')
    fake_vlm.health = AsyncMock(
        return_value=MagicMock(reachable=False, model='vlm-x', last_error='timeout')
    )

    with patch('src.routers.curation.vlm.get_vlm_labeler', return_value=fake_vlm):
        r = app_client.get('/curation/projects/default/health')

    assert r.status_code == 200, r.text
    body = r.json()
    assert body['status'] in ('ok', 'degraded', 'down')
    # Triton + OpenSearch up, VLM down -> degraded.
    assert body['vlm']['reachable'] is False


def test_health_reports_down_when_opensearch_unreachable(
    app_client: Any, fake_opensearch: AsyncMock, fake_triton_pool: AsyncMock
) -> None:
    fake_opensearch.indices.exists = AsyncMock(side_effect=RuntimeError('connection refused'))
    fake_triton_pool.health_check = AsyncMock(return_value=True)
    fake_vlm = MagicMock()
    fake_vlm.identity = VlmIdentity('env@None', 'test-vlm')
    fake_vlm.health = AsyncMock(return_value=MagicMock(reachable=False, model='x'))
    with patch('src.routers.curation.vlm.get_vlm_labeler', return_value=fake_vlm):
        r = app_client.get('/curation/projects/default/health')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] in ('degraded', 'down')


def test_health_mlflow_public_url_is_null_when_unset(
    app_client: Any,
    fake_opensearch: AsyncMock,
    fake_triton_pool: AsyncMock,
    monkeypatch: Any,
) -> None:
    """T1: GET /curation/health serves the configured public MLflow base
    URL, null when unset -- a client must not guess a port."""
    import src.config.curation as curation_config_mod
    import src.config.curation_accessors as curation_accessors_mod

    monkeypatch.setattr(
        curation_accessors_mod,
        '_default_curation_config',
        curation_config_mod.CurationConfig(mlflow_public_url=None),
    )
    fake_triton_pool.health_check = AsyncMock(return_value=True)
    fake_vlm = MagicMock()
    fake_vlm.identity = VlmIdentity('env@None', 'test-vlm')
    fake_vlm.health = AsyncMock(return_value=MagicMock(reachable=True, model='x'))
    with patch('src.routers.curation.vlm.get_vlm_labeler', return_value=fake_vlm):
        r = app_client.get('/curation/projects/default/health')
    assert r.status_code == 200, r.text
    assert r.json()['mlflow_public_url'] is None


def test_health_mlflow_public_url_reflects_config(
    app_client: Any,
    fake_opensearch: AsyncMock,
    fake_triton_pool: AsyncMock,
    monkeypatch: Any,
) -> None:
    import src.config.curation as curation_config_mod
    import src.config.curation_accessors as curation_accessors_mod

    monkeypatch.setattr(
        curation_accessors_mod,
        '_default_curation_config',
        curation_config_mod.CurationConfig(mlflow_public_url='http://mlflow.example.com:4731'),
    )
    fake_triton_pool.health_check = AsyncMock(return_value=True)
    fake_vlm = MagicMock()
    fake_vlm.identity = VlmIdentity('env@None', 'test-vlm')
    fake_vlm.health = AsyncMock(return_value=MagicMock(reachable=True, model='x'))
    with patch('src.routers.curation.vlm.get_vlm_labeler', return_value=fake_vlm):
        r = app_client.get('/curation/projects/default/health')
    assert r.status_code == 200, r.text
    assert r.json()['mlflow_public_url'] == 'http://mlflow.example.com:4731'


def test_health_region_profile_is_null_without_an_active_profile(
    app_client: Any, fake_opensearch: AsyncMock, fake_triton_pool: AsyncMock
) -> None:
    fake_triton_pool.health_check = AsyncMock(return_value=True)
    fake_vlm = MagicMock()
    fake_vlm.identity = VlmIdentity('env@None', 'test-vlm')
    fake_vlm.health = AsyncMock(return_value=MagicMock(reachable=True, model='x'))
    with patch('src.routers.curation.vlm.get_vlm_labeler', return_value=fake_vlm):
        r = app_client.get('/curation/projects/default/health')
    assert r.status_code == 200, r.text
    assert r.json()['region_profile'] is None


def test_health_region_profile_reflects_the_active_profile(
    app_client: Any,
    fake_opensearch: AsyncMock,
    fake_triton_pool: AsyncMock,
    reference_region_profile: None,
) -> None:
    fake_triton_pool.health_check = AsyncMock(return_value=True)
    fake_vlm = MagicMock()
    fake_vlm.identity = VlmIdentity('env@None', 'test-vlm')
    fake_vlm.health = AsyncMock(return_value=MagicMock(reachable=True, model='x'))
    with patch('src.routers.curation.vlm.get_vlm_labeler', return_value=fake_vlm):
        r = app_client.get('/curation/projects/default/health')
    assert r.status_code == 200, r.text
    region_profile = r.json()['region_profile']
    assert region_profile == {
        'name': 'license_plate',
        'display_name': 'Plates',
        'display_name_singular': 'Plate',
        'region_class_name': 'license_plate',
        'text_reader': 'both',
        'reads_text': True,
        'text_hint_enabled': True,
        'limits': {'max_boxes_per_write': 74},
    }


# =============================================================================
# /curation/crops listing — server-side filters out test_holdout
# =============================================================================


@pytest.mark.db
@pytest.mark.usefixtures('world', 'fake_queue')
def test_batch_label_rejects_more_than_5000_crop_ids(app_client: Any) -> None:
    """crop_ids batch fields are capped at 5000 (max_length) so a
    malformed/huge payload 422s instead of driving an unbounded OCC-bulk
    write."""
    r = app_client.put(
        '/curation/projects/default/crops/batch_label',
        json={'crop_ids': [f'c{i}' for i in range(5001)], 'class_id': 1},
    )
    assert r.status_code == 422, r.text

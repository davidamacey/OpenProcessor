"""Router-level tests for the curation export endpoints.

Exercises ``POST /curation/export/yolo`` passing ``version_tag``/``seed``
through to :class:`~src.services.curation.export.GenericYoloExportService`,
plus the registry-artifact-serving endpoints (pure filesystem serving).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from _route_helpers import api_routes
from fastapi.testclient import TestClient
from fixtures.fake_bucket import use_bucket_store

from src.core.exceptions import RequestRejectedError
from src.routers.curation._export_models import ExportYoloRequest
from src.routers.curation.export import (
    export_yolo as export_yolo_handler,
    preview_export_yolo as preview_handler,
)
from src.routers.curation.near_dup_gate import require_near_dup_fresh
from src.services.curation.export_models import ExportPreview, ExportResult, SplitCounts
from src.services.server_settings.model import ServerSettings
from tests._fake_args import fastapi_app
from tests._server_settings_fake import serve_server_settings


def _assert_names_only(body: Any, *forbidden: str) -> None:
    """No string anywhere in a wire body is a path under the exports folder or the store."""
    if isinstance(body, dict):
        for value in body.values():
            _assert_names_only(value, *forbidden)
    elif isinstance(body, list):
        for value in body:
            _assert_names_only(value, *forbidden)
    elif isinstance(body, str):
        assert not body.startswith('/'), body
        assert not any(root in body for root in forbidden), body


@pytest.fixture(autouse=True)
def _bound_project(monkeypatch: pytest.MonkeyPatch) -> None:
    """The handlers read the bound project's id for the export source; the services are fakes."""
    for module in ('export', 'export_single_class'):
        monkeypatch.setattr(
            f'src.routers.curation.{module}.current_project_id', lambda: uuid.UUID(int=5)
        )


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.curation.export import GenericYoloExportService


@pytest.mark.asyncio
async def test_export_yolo_handler_passes_version_tag_and_seed_to_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def _fake_export_dataset(self: GenericYoloExportService, **kwargs: Any) -> ExportResult:
        captured.update(kwargs)
        return ExportResult(
            export_dir='/tmp/fake-export',
            version_tag=kwargs.get('version_tag', ''),
            dataset_sha='deadbeef',
            split_counts=SplitCounts(),
            image_count=0,
            class_count=0,
            classes_with_objects=0,
            started_at='2026-01-01T00:00:00+00:00',
            finished_at='2026-01-01T00:00:01+00:00',
        )

    monkeypatch.setattr(
        'src.services.curation.export.GenericYoloExportService.export_dataset',
        _fake_export_dataset,
    )

    payload = ExportYoloRequest(version_tag='audit-smoke-v1', seed=1234, max_images=5)
    response = await export_yolo_handler(payload, MagicMock(), ServerSettings())

    assert captured.get('version_tag') == 'audit-smoke-v1'
    assert captured.get('seed') == 1234
    assert captured.get('require_fully_labeled_images') is False
    assert response['version_tag'] == 'audit-smoke-v1'
    assert response['export_name'] == 'fake-export'
    assert not {'export_dir', 'manifest_path', 'data_yaml_path', 'current_symlink'} & set(response)
    _assert_names_only(response, '/tmp')


@pytest.mark.asyncio
async def test_export_yolo_handler_passes_the_export_name_to_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def _fake_export_dataset(self: GenericYoloExportService, **kwargs: Any) -> ExportResult:
        captured.update(kwargs)
        return ExportResult(
            export_dir='/tmp/fake-export/v7',
            version_tag='',
            dataset_sha='deadbeef',
            split_counts=SplitCounts(),
            image_count=0,
            class_count=0,
            classes_with_objects=0,
            started_at='2026-01-01T00:00:00+00:00',
            finished_at='2026-01-01T00:00:01+00:00',
        )

    monkeypatch.setattr(
        'src.services.curation.export.GenericYoloExportService.export_dataset',
        _fake_export_dataset,
    )

    response = await export_yolo_handler(
        ExportYoloRequest(export_name='v7'), MagicMock(), ServerSettings()
    )

    assert captured['export_name'] == 'v7'
    assert response['export_name'] == 'v7'


@pytest.mark.asyncio
async def test_export_yolo_handler_passes_the_partial_frame_flag_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def _fake_export_dataset(self: GenericYoloExportService, **kwargs: Any) -> ExportResult:
        captured.update(kwargs)
        return ExportResult(
            export_dir='/tmp/fake-export',
            version_tag='',
            dataset_sha='deadbeef',
            split_counts=SplitCounts(train=8, val=1, test=1),
            image_count=10,
            class_count=2,
            classes_with_objects=2,
            started_at='2026-01-01T00:00:00+00:00',
            finished_at='2026-01-01T00:00:01+00:00',
            object_count=17,
            split_object_counts=SplitCounts(train=13, val=2, test=2),
            unlabeled_items_on_exported_images=0,
            images_with_unlabeled_items=0,
            images_dropped_not_fully_labeled=3,
        )

    monkeypatch.setattr(
        'src.services.curation.export.GenericYoloExportService.export_dataset',
        _fake_export_dataset,
    )

    payload = ExportYoloRequest(require_fully_labeled_images=True)
    response = await export_yolo_handler(payload, MagicMock(), ServerSettings())

    assert captured['require_fully_labeled_images'] is True
    assert response['image_count'] == 10
    assert response['object_count'] == 17
    assert response['split_counts'] == {'train': 8, 'val': 1, 'test': 1}
    assert response['split_object_counts'] == {'train': 13, 'val': 2, 'test': 2}
    assert response['require_fully_labeled_images'] is True
    assert response['images_dropped_not_fully_labeled'] == 3
    assert response['unlabeled_items_on_exported_images'] == 0
    assert response['images_with_unlabeled_items'] == 0


@pytest.mark.asyncio
async def test_export_yolo_response_surfaces_skipped_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``POST /curation/export/yolo`` must surface the manifest's
    ``skipped_items`` (items scrolled off the index but left out of the
    export, by reason) — it was silently dropped on the wire before."""

    async def _fake_export_dataset(self: GenericYoloExportService, **_kwargs: Any) -> ExportResult:
        return ExportResult(
            export_dir='/tmp/fake-export',
            version_tag='',
            dataset_sha='deadbeef',
            split_counts=SplitCounts(),
            image_count=0,
            class_count=0,
            classes_with_objects=0,
            started_at='2026-01-01T00:00:00+00:00',
            finished_at='2026-01-01T00:00:01+00:00',
            skipped_items={'no_image_id': 3, 'no_usable_box_or_class': 5},
        )

    monkeypatch.setattr(
        'src.services.curation.export.GenericYoloExportService.export_dataset',
        _fake_export_dataset,
    )

    response = await export_yolo_handler(ExportYoloRequest(), MagicMock(), ServerSettings())

    assert response['skipped_items'].model_dump() == {
        'no_image_id': 3,
        'no_usable_box_or_class': 5,
    }


# =============================================================================
# Registry artifact download endpoint
# =============================================================================


@pytest.fixture
def app_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from _curation_app import shared_curation_app

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    app = shared_curation_app(curation_router)
    # a fresh near-duplicate state (the refusal itself is covered in tests/near_duplicates)
    app.dependency_overrides[require_near_dup_fresh] = lambda: None
    app.dependency_overrides[get_db] = lambda: None  # the services are fakes; none reads it
    serve_server_settings(monkeypatch)
    return TestClient(app)


def test_export_yolo_refuses_while_the_near_duplicate_groups_are_stale(
    app_client: TestClient,
) -> None:
    async def stale() -> None:
        raise RequestRejectedError(409, {'code': 'near_dup_stale', 'levels': []})

    fastapi_app(app_client).dependency_overrides[require_near_dup_fresh] = stale
    response = app_client.post('/curation/projects/default/export/yolo', json={})
    assert response.status_code == 409, response.text
    assert response.json()['detail']['code'] == 'near_dup_stale'


def test_export_yolo_rejects_unknown_keys(app_client: TestClient) -> None:
    """G-16: /export/yolo used to silently ignore unknown keys (e.g. a
    'classes' field a caller might expect to narrow the export -- that
    lives on /export/single_class or train's include_classes instead).
    422, not a silent full export."""
    response = app_client.post(
        '/curation/projects/default/export/yolo', json={'classes': ['car', 'truck']}
    )
    assert response.status_code == 422, response.text
    assert 'classes' in response.text


def test_export_yolo_still_accepts_known_fields(app_client: TestClient) -> None:
    response = app_client.post(
        '/curation/projects/default/export/yolo',
        json={'version_tag': 'v1', 'seed': 7, 'max_images': 10},
    )
    # Not 422 -- may fail downstream (no real OpenSearch data), but the
    # request body itself must validate.
    assert response.status_code != 422, response.text


def test_export_registry_route_is_mounted(app_client: TestClient) -> None:
    route_paths = {route.path for route in api_routes(fastapi_app(app_client))}
    assert '/curation/projects/{project}/export/registry/{artifact}' in route_paths

    # Point resolution at a directory with nothing in it — the whitelist
    # check + directory resolution both run, we just want to prove the URL
    # actually reaches our handler (any non-405 status is fine here; the
    # exact 404 behavior for a missing current export is covered below).
    for artifact in ('class_registry.json', 'data.yaml', 'manifest.json'):
        response = app_client.get(f'/curation/projects/default/export/registry/{artifact}')
        assert response.status_code != 405


EXPORT_NAME = '20260912T000000Z_v7-test'


def _exports_folder(export_store: Path) -> Path:
    """The bound project's exports folder in the local store (the project has the key 1)."""
    return export_store / 'projects' / '1' / 'derived' / 'exports'


@pytest.fixture
def fake_export_dir(export_store: Path) -> Path:
    export_dir = _exports_folder(export_store) / EXPORT_NAME
    export_dir.mkdir(parents=True)
    (export_dir / 'class_registry.json').write_text('{"classes": ["car", "truck"]}\n')
    (export_dir / 'data.yaml').write_text('nc: 2\nnames: [car, truck]\n')
    (export_dir / 'manifest.json').write_text('{"dataset_sha": "deadbeef"}\n')
    (export_dir / 'label_stats.json').write_text('{"car": 10}\n')
    (export_dir.parent / 'current').symlink_to(export_dir.name, target_is_directory=True)
    return export_dir


@pytest.mark.parametrize(
    ('artifact', 'content_type'),
    [
        ('class_registry.json', 'application/json'),
        ('data.yaml', 'application/x-yaml'),
        ('manifest.json', 'application/json'),
        ('label_stats.json', 'application/json'),
    ],
)
def test_registry_artifact_happy_path(
    app_client: TestClient,
    fake_export_dir: Path,
    artifact: str,
    content_type: str,
) -> None:
    del fake_export_dir  # the folder and its `current` link

    response = app_client.get(f'/curation/projects/default/export/registry/{artifact}')

    assert response.status_code == 200
    assert response.content == b''  # the front sends the object named by the header
    assert response.headers['x-op-store-key'] == (
        f'projects/1/derived/exports/{EXPORT_NAME}/{artifact}'
    )
    assert response.headers['content-type'].startswith(content_type)
    assert f'filename="{artifact}"' in response.headers['content-disposition']
    assert response.headers['content-disposition'].startswith('attachment')
    assert response.headers['cache-control'] == 'no-store'


def test_registry_artifact_unknown_name_short_circuits_before_filesystem(
    app_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(_artifact: str) -> str:
        msg = 'the store must not be asked for a non-whitelisted artifact'
        raise AssertionError(msg)

    monkeypatch.setattr('src.routers.curation.export.current_artifact_key', _boom)

    response = app_client.get('/curation/projects/default/export/registry/nonexistent.yaml')

    assert response.status_code == 404


@pytest.mark.parametrize(
    'artifact',
    [
        '../../../../etc/passwd',
        '..%2F..%2F..%2F..%2Fetc%2Fpasswd',
        '..%252F..%252Fetc%252Fpasswd',
    ],
)
def test_registry_artifact_path_traversal_rejected(
    app_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
) -> None:
    def _boom(_artifact: str) -> str:
        msg = 'the store must not be asked for a path-traversal attempt'
        raise AssertionError(msg)

    monkeypatch.setattr('src.routers.curation.export.current_artifact_key', _boom)

    response = app_client.get(f'/curation/projects/default/export/registry/{artifact}')

    assert response.status_code == 404


def test_registry_artifact_no_current_export_returns_actionable_404(
    app_client: TestClient, export_store: Path
) -> None:
    del export_store  # an empty store: no export was ever made

    response = app_client.get('/curation/projects/default/export/registry/manifest.json')

    assert response.status_code == 404
    assert 'export' in response.json()['detail'].lower()
    assert 'POST /curation/export/yolo' in response.json()['detail']


def test_registry_artifact_missing_file_in_valid_export_dir(
    app_client: TestClient,
    export_store: Path,
) -> None:
    export_dir = _exports_folder(export_store) / '20260912T000000Z_v7-partial'
    export_dir.mkdir(parents=True)
    (export_dir / 'manifest.json').write_text('{}\n')
    (export_dir.parent / 'current').symlink_to(export_dir.name, target_is_directory=True)
    # class_registry.json deliberately absent.

    response = app_client.get('/curation/projects/default/export/registry/class_registry.json')

    assert response.status_code == 404
    assert 'class_registry.json' in response.json()['detail']
    assert 'x-op-store-key' not in response.headers


def test_registry_artifact_names_the_current_export_of_a_bucket_to_the_front(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With a bucket the pointer object, not a symlink, says which export is current, and the route
    sends no byte: the front reads the object."""
    client, _scratch = use_bucket_store(monkeypatch, tmp_path)
    prefix = 'projects/1/derived/exports'
    client.objects[f'{prefix}/current.json'] = b'{"target": "20260912T000000Z"}'
    client.objects[f'{prefix}/20260912T000000Z/manifest.json'] = b'{}'

    response = app_client.get('/curation/projects/default/export/registry/manifest.json')
    assert response.status_code == 200
    assert response.content == b''
    assert response.headers['x-op-store-key'] == f'{prefix}/20260912T000000Z/manifest.json'

    missing = app_client.get('/curation/projects/default/export/registry/class_registry.json')
    assert missing.status_code == 404
    assert 'class_registry.json' in missing.json()['detail']


# =============================================================================
# Single-class / class-subset export endpoints
# =============================================================================


def test_single_class_routes_are_mounted(app_client: TestClient) -> None:
    route_paths = {route.path for route in api_routes(fastapi_app(app_client))}
    assert '/curation/projects/{project}/export/single_class' in route_paths
    assert '/curation/projects/{project}/export/single_class/status' in route_paths


@pytest.mark.asyncio
async def test_single_class_handler_builds_the_profile_from_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The target vocabulary comes from the REQUEST, not from anything
    hardcoded in the service — the whole point of G2's genericization."""
    from src.routers.curation._export_models import ExportSingleClassRequest
    from src.routers.curation.export_single_class import (
        export_single_class as export_single_class_handler,
    )
    from src.services.curation.export_models import (
        SingleClassExportProfile,
        SingleClassExportResult,
        SplitCounts,
    )
    from src.services.curation.export_single_class import SingleClassExportService

    captured: dict[str, Any] = {}

    def _fake_init(
        self: SingleClassExportService,
        *,
        profile: SingleClassExportProfile,
        **_kwargs: Any,
    ) -> None:
        captured['profile'] = profile

    async def _fake_export(
        self: SingleClassExportService,
        **kwargs: Any,
    ) -> SingleClassExportResult:
        captured.update(kwargs)
        return SingleClassExportResult(
            export_dir='/tmp/fake-single-class',
            version_tag=kwargs.get('version_tag', ''),
            dataset_sha='abc123',
            frozen_test_sha='def456',
            split_counts=SplitCounts(train=8, val=1, test=1),
            image_count=10,
            class_count=2,
            positive_images=10,
            background_images=0,
            started_at='2026-01-01T00:00:00+00:00',
            finished_at='2026-01-01T00:00:05+00:00',
        )

    monkeypatch.setattr(SingleClassExportService, '__init__', _fake_init)
    monkeypatch.setattr(SingleClassExportService, 'export', _fake_export)

    payload = ExportSingleClassRequest(
        version_tag='subset-v1',
        class_ids=[7, 3],
        profile_name='regions',
        box_source='region',
        region_class_name='region',
        seed=99,
        max_positive_images=250,
        img_max_side=640,
    )
    response = await export_single_class_handler(payload, MagicMock())

    profile = captured['profile']
    assert profile.class_ids == (7, 3)
    assert profile.name == 'regions'
    assert profile.box_source == 'region'
    assert profile.region_class_name == 'region'
    assert captured['seed'] == 99
    assert captured['max_positive_images'] == 250
    assert captured['img_max_side'] == 640
    assert captured['include_plate_text'] is False
    assert response['dataset_sha'] == 'abc123'
    assert response['frozen_test_sha'] == 'def456'
    assert response['positives_zero_warning'] is False
    assert response['profile_name'] == 'regions'
    assert response['export_name'] == 'fake-single-class'
    assert not {'export_dir', 'manifest_path', 'data_yaml_path', 'current_symlink'} & set(response)
    _assert_names_only(response, '/tmp')


@pytest.mark.asyncio
async def test_single_class_handler_maps_bad_config_to_422_not_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty class_ids is a caller mistake, not a server fault."""
    from fastapi import HTTPException

    from src.routers.curation._export_models import ExportSingleClassRequest
    from src.routers.curation.export_single_class import (
        export_single_class as export_single_class_handler,
    )
    from src.services.curation.export_single_class import SingleClassExportService

    async def _raise(self: SingleClassExportService, **_kwargs: Any) -> None:
        msg = "box_source='item' requires a non-empty profile.class_ids"
        raise ValueError(msg)

    monkeypatch.setattr(SingleClassExportService, 'export', _raise)

    with pytest.raises(HTTPException) as excinfo:
        await export_single_class_handler(ExportSingleClassRequest(), MagicMock())

    assert excinfo.value.status_code == 422
    assert 'class_ids' in str(excinfo.value.detail)


def test_single_class_status_is_idle_before_any_export(app_client: TestClient) -> None:
    response = app_client.get(
        '/curation/projects/default/export/single_class/status?profile_name=never-run'
    )

    assert response.status_code == 200
    assert response.json() == {
        'status': 'idle',
        'last_run': None,
        'profile_name': 'never-run',
    }


def test_single_class_status_reports_the_manifest(
    app_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json

    export_dir = tmp_path / '20260921T000000Z'
    export_dir.mkdir()
    (export_dir / 'manifest.json').write_text(
        json.dumps(
            {
                'dataset_kind': 'single_class',
                'dataset_sha': 'cafe1234',
                'frozen_test_sha': 'beef5678',
                'finished_at': '2026-09-21T00:00:05+00:00',
                'class_count': 1,
                'class_names': ['region'],
                'image_count': 42,
                'positive_images': 40,
                'background_images': 2,
                'false_positive_background_images': 2,
                'positives_zero_warning': False,
                'split_counts': {'train': 34, 'val': 4, 'test': 4},
            }
        )
    )
    monkeypatch.setattr(
        'src.routers.curation.export_single_class._resolve_current_dir',
        lambda _profile_name: export_dir,
    )

    body = app_client.get(
        '/curation/projects/default/export/single_class/status?profile_name=regions'
    ).json()

    assert body['status'] == 'success'
    assert body['profile_name'] == 'regions'
    assert body['export_name'] == '20260921T000000Z'
    assert 'export_dir' not in body
    _assert_names_only(body, str(tmp_path))
    assert body['dataset_sha'] == 'cafe1234'
    assert body['frozen_test_sha'] == 'beef5678'
    assert body['class_names'] == ['region']
    assert body['split_counts'] == {'train': 34, 'val': 4, 'test': 4}


def test_single_class_status_unknown_when_manifest_unreadable(
    app_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    export_dir = tmp_path / '20260921T000001Z'
    export_dir.mkdir()
    (export_dir / 'manifest.json').write_text('{ not json')
    monkeypatch.setattr(
        'src.routers.curation.export_single_class._resolve_current_dir',
        lambda _profile_name: export_dir,
    )

    body = app_client.get('/curation/projects/default/export/single_class/status').json()

    assert body['status'] == 'unknown'
    assert body['export_name'] == export_dir.name
    assert 'export_dir' not in body


@pytest.mark.asyncio
async def test_export_preview_handler_passes_the_export_options_and_serves_the_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def _fake_preview(self: GenericYoloExportService, **kwargs: Any) -> ExportPreview:
        captured.update(kwargs)
        return ExportPreview(1, 1, 38, 0, 0, 'Only 1 image would be exported.')

    monkeypatch.setattr(
        'src.services.curation.export.GenericYoloExportService.preview_dataset', _fake_preview
    )

    response = await preview_handler(
        ExportYoloRequest(require_fully_labeled_images=True, max_images=50), MagicMock()
    )

    assert captured['require_fully_labeled_images'] is True
    assert captured['max_images'] == 50
    assert response.image_count == 1
    assert response.images_dropped_not_fully_labeled == 38
    assert response.warning == 'Only 1 image would be exported.'


pytestmark = pytest.mark.usefixtures('export_store')


@pytest.mark.asyncio
async def test_single_class_handler_passes_the_plate_text_option_and_maps_its_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``include_plate_text`` reaches the service; the mode's refusal is the typed 400
    ``plate_text_off`` (the one the text search answers), not a 500."""
    from fastapi import HTTPException

    from src.routers.curation._export_models import ExportSingleClassRequest
    from src.routers.curation.export_single_class import (
        export_single_class as export_single_class_handler,
    )
    from src.services.curation.export_single_class import SingleClassExportService
    from src.services.curation.plate_text_mode import PlateTextOffError

    captured: dict[str, Any] = {}

    async def _refuse(self: SingleClassExportService, **kwargs: Any) -> None:
        captured.update(kwargs)
        raise PlateTextOffError('exported')

    monkeypatch.setattr(SingleClassExportService, 'export', _refuse)

    payload = ExportSingleClassRequest(box_source='region', include_plate_text=True)
    with pytest.raises(HTTPException) as excinfo:
        await export_single_class_handler(payload, MagicMock())

    assert captured['include_plate_text'] is True
    assert excinfo.value.status_code == 400
    detail = excinfo.value.detail
    assert isinstance(detail, dict)
    assert detail['error'] == 'plate_text_off'
    assert 'exported' in detail['message']

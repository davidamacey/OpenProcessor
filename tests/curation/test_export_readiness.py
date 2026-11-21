"""DQ-M9: exports refuse to be empty, and preflight blocks empty exports.

- ``POST /export/yolo`` with nothing exportable (0 validated items, or
  every validated item on an unregistered class) is a ``422`` with the
  reason, and writes no directory and no ``current`` symlink.
- Every export records its id (``dataset_export_id``) in its manifest.
- ``POST /train/preflight`` blocks an export with 0 images.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _class_registry_fake import InMemoryRegistry
from _export_source_fake import EXPORT_ID, FakeExportSource, manifest_row
from _train_run_fakes import install_run_fakes
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config import CurationConfig
from src.services.curation.export import GenericYoloExportService
from src.services.curation.export_readiness import NothingToExportError, export_size_check


pytest_plugins = ['_records_world']


def _service(
    tmp_path: Path, rows: list[dict[str, Any]], *, export_id: uuid.UUID = EXPORT_ID
) -> GenericYoloExportService:
    cfg = CurationConfig(export_root=tmp_path / 'exports')
    reg = InMemoryRegistry()
    reg.add('sedan')
    return GenericYoloExportService(
        FakeExportSource(rows, export_id=export_id), config=cfg, registry=reg
    )


# ----------------------------------------------------------------- export side


@pytest.mark.asyncio
async def test_export_with_no_validated_items_refuses(tmp_path: Path) -> None:
    service = _service(tmp_path, [])
    with pytest.raises(NothingToExportError, match='0 items'):
        await service.export_dataset(copy_images=False)
    root = tmp_path / 'exports'
    assert not root.exists() or not any(root.iterdir())


@pytest.mark.asyncio
async def test_export_with_only_unregistered_classes_refuses(tmp_path: Path) -> None:
    service = _service(tmp_path, [manifest_row('a', 77), manifest_row('b', 78)])
    with pytest.raises(NothingToExportError, match='not in the class registry'):
        await service.export_dataset(copy_images=False)
    assert not (tmp_path / 'exports' / 'current').exists()


# the export's retention prune and item space are read from PostgreSQL
@pytest.mark.db
@pytest.mark.usefixtures('world')
@pytest.mark.asyncio
async def test_export_manifest_records_the_dataset_export_id(tmp_path: Path) -> None:
    service = _service(tmp_path, [manifest_row('a', 0)])
    result = await service.export_dataset(copy_images=False)
    manifest = json.loads(Path(result.manifest_path).read_text(encoding='utf-8'))
    assert manifest['dataset_export_id'] == str(EXPORT_ID)
    assert 'items_index' not in manifest


def test_export_router_maps_nothing_to_export_to_422(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router
    from src.routers.curation.near_dup_gate import require_near_dup_fresh

    async def _refuse(self: Any, **_kw: Any) -> Any:
        raise NothingToExportError('0 items are class_validated')

    monkeypatch.setattr(GenericYoloExportService, 'export_dataset', _refuse)
    monkeypatch.setattr('src.routers.curation.export.current_project_id', lambda: uuid.UUID(int=5))
    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: (
        AsyncMock()
    )  # FastAPI parses a class here as a dependency with parameters
    app.dependency_overrides[require_near_dup_fresh] = lambda: None  # the gate reads PostgreSQL
    app.dependency_overrides[get_db] = lambda: None  # the refused export never touches it
    r = TestClient(app).post('/curation/projects/default/export/yolo', json={})
    assert r.status_code == 422
    assert '0 items are class_validated' in r.json()['detail']


# ------------------------------------------------------------ preflight rules


def test_size_check() -> None:
    assert export_size_check({'image_count': 0})[0] == 'block'
    assert export_size_check({'split_counts': {'train': 0, 'val': 0, 'test': 0}})[0] == 'block'
    assert export_size_check({'image_count': 23})[0] == 'ok'
    assert export_size_check({})[0] == 'unknown'


# ------------------------------------------------------- preflight end-to-end


@pytest.fixture
def train_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    install_run_fakes(monkeypatch)  # the active-run check reads PostgreSQL otherwise

    class _Reg:
        async def snapshot(self, *_a: Any, **_k: Any) -> Any:
            return self.load()

        def load(self) -> Any:
            class _Snap:
                classes: list[Any] = []

            return _Snap()

        def get(self, _cid: int) -> Any:
            return None

    monkeypatch.setattr('src.services.training.preflight_run.get_class_registry', _Reg)

    monkeypatch.setattr('src.services.training.preflight_checks.get_class_registry', _Reg)
    fake = AsyncMock()
    fake.search = AsyncMock(return_value={'hits': {'hits': [], 'total': {'value': 0}}})
    fake.count = AsyncMock(return_value={'count': 0})

    from src.routers.curation._common import _raw_opensearch_dep
    from src.routers.curation.train import router as train_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, train_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app)


def _single_class_export(tmp_path: Path, **manifest: Any) -> str:
    d = tmp_path / 'single'
    d.mkdir()
    base = {
        'dataset_kind': 'single_class',
        'class_name': 'region',
        'positive_images': 20,
        'image_count': 23,
        'split_counts': {'train': 19, 'val': 2, 'test': 2},
    }
    (d / 'manifest.json').write_text(json.dumps({**base, **manifest}))
    return str(d)


def _check(body: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in body['checks'] if c['name'] == name)


def test_preflight_judges_an_export_by_its_manifest_without_a_generation_row(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    export_dir = _single_class_export(project_export_root, dataset_export_id=str(EXPORT_ID))
    r = train_client.post(
        '/curation/projects/default/train/preflight',
        json={'dataset_export_dir': export_dir, 'profile': 'medium'},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert _check(body, 'export_not_empty')['severity'] == 'ok'
    assert 'export_generation' not in {c['name'] for c in body['checks']}


def test_preflight_blocks_an_empty_multi_class_export(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    d = project_export_root / 'multi'
    (d / 'labels' / 'train').mkdir(parents=True)
    (d / 'manifest.json').write_text(
        json.dumps({'image_count': 0, 'split_counts': {}, 'dataset_export_id': str(EXPORT_ID)})
    )
    body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={'dataset_export_dir': str(d), 'profile': 'medium'},
    ).json()
    assert _check(body, 'export_not_empty')['severity'] == 'block'
    assert body['blocked'] is True


class _EmptyOpenSearch:
    """The single-class exporter still scrolls the search index: it has no hits."""

    async def search(self, index: str, body: dict[str, Any], scroll: str | None = None) -> dict:
        return {'_scroll_id': 's', 'hits': {'hits': []}}

    async def scroll(self, scroll_id: str, scroll: str) -> dict:
        return {'_scroll_id': scroll_id, 'hits': {'hits': []}}

    async def clear_scroll(self, scroll_id: str) -> None:
        return None


@pytest.mark.asyncio
async def test_single_class_export_with_no_matching_item_refuses(tmp_path: Path) -> None:
    from src.config.region_fields import RegionFields
    from src.services.curation.export_models import SingleClassExportProfile
    from src.services.curation.export_single_class import SingleClassExportService

    cfg = CurationConfig(export_root=tmp_path / 'exports', source_root=tmp_path / 'images')
    reg = InMemoryRegistry()
    reg.add('car')
    service = SingleClassExportService(
        _EmptyOpenSearch(),
        source=FakeExportSource(),
        profile=SingleClassExportProfile(name='cars', class_ids=(0,)),
        config=cfg,
        registry=reg,
        region_fields=RegionFields(),
    )
    with pytest.raises(NothingToExportError, match='nothing to export'):
        await service.export(copy_images=False)
    root = tmp_path / 'exports'
    assert not root.exists() or not any(p.is_file() for p in root.rglob('*'))

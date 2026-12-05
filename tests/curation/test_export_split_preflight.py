"""Training preflight blocks an export that can't train: a split with no
instances overall, or a class the run trains on with nothing in train or
val.

``export_not_empty`` alone counted total images, so an export of
``train=0, val=0, test=174`` passed preflight as "All checks passed".
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from _class_registry_fake import InMemoryRegistry
from _train_run_fakes import install_run_fakes
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.services.curation import dataset_thresholds as thresholds
from src.services.curation.export_readiness import export_class_split_check, export_splits_check


if TYPE_CHECKING:
    from pathlib import Path


def _class_row(class_id: int, name: str, train: int, val: int, test: int) -> dict[str, Any]:
    return {
        'class_id': class_id,
        'export_id': class_id,
        'class_name': name,
        'train': train,
        'val': val,
        'test': test,
    }


BALANCED = [
    _class_row(0, 'alpha', 27, 3, 5),
    _class_row(1, 'beta', 27, 3, 5),
    _class_row(2, 'gamma', 27, 3, 5),
]


# -------------------------------------------------------------- pure checks


def test_splits_check_blocks_the_all_test_export_naming_the_empty_splits() -> None:
    sev, msg, detail = export_splits_check({'split_counts': {'train': 0, 'val': 0, 'test': 174}})
    assert sev == 'block'
    assert 'train' in msg
    assert 'val' in msg
    assert detail['split_counts'] == {'train': 0, 'val': 0, 'test': 174}
    assert detail['empty_splits'] == ['train', 'val']


def test_splits_check_blocks_val_only_gap() -> None:
    sev, msg, detail = export_splits_check({'split_counts': {'train': 90, 'val': 0, 'test': 10}})
    assert sev == 'block'
    assert detail['empty_splits'] == ['val']
    assert "'val'" in msg


def test_splits_check_ok_and_unknown() -> None:
    assert export_splits_check({'split_counts': {'train': 9, 'val': 1, 'test': 0}})[0] == 'ok'
    assert export_splits_check({})[0] == 'unknown'
    assert export_splits_check({'image_count': 3})[0] == 'unknown'


def test_class_split_check_names_the_class_and_split() -> None:
    rows = [*BALANCED[:2], _class_row(2, 'gamma', 4, 0, 5), _class_row(3, 'delta', 0, 0, 5)]
    sev, msg, detail = export_class_split_check({'class_split_counts': rows}, None)
    assert sev == 'block'
    assert 'gamma' in msg
    assert 'delta' in msg
    assert 'alpha' not in msg
    gaps = {g['class_name']: g['missing_splits'] for g in detail['classes']}
    assert gaps == {'gamma': ['val'], 'delta': ['train', 'val']}


def test_class_split_check_only_judges_included_classes() -> None:
    rows = [*BALANCED[:2], _class_row(2, 'gamma', 4, 0, 5)]
    manifest = {'class_split_counts': rows}
    assert export_class_split_check(manifest, [0, 1])[0] == 'ok'
    sev, msg, _ = export_class_split_check(manifest, [1, 2])
    assert sev == 'block'
    assert 'gamma' in msg


def test_class_split_check_uses_the_threshold_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation import export_readiness

    monkeypatch.setattr(export_readiness, 'MIN_VAL_INSTANCES_PER_CLASS', 4)
    sev, _msg, detail = export_class_split_check({'class_split_counts': BALANCED}, None)
    assert sev == 'block'
    assert len(detail['classes']) == 3
    assert thresholds.MIN_TRAIN_INSTANCES_PER_CLASS == 1
    assert thresholds.MIN_VAL_INSTANCES_PER_CLASS == 1


def test_class_split_check_unknown_without_per_class_counts() -> None:
    assert export_class_split_check({'split_counts': {'train': 1}}, None)[0] == 'unknown'


def test_class_split_check_ok_when_every_class_is_covered() -> None:
    sev, msg, _ = export_class_split_check({'class_split_counts': BALANCED}, None)
    assert sev == 'ok'
    assert '3' in msg


# ------------------------------------------------------ preflight end-to-end


@pytest.fixture
def train_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    install_run_fakes(monkeypatch)  # the active-run check reads PostgreSQL otherwise
    empty_registry = InMemoryRegistry()

    def _registry() -> InMemoryRegistry:
        return empty_registry

    monkeypatch.setattr('src.services.training.preflight_run.get_class_registry', _registry)

    monkeypatch.setattr('src.services.training.preflight_checks.get_class_registry', _registry)
    from src.core.db_session import get_db
    from src.routers.curation.train import router as train_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, train_router)
    app.dependency_overrides[get_db] = lambda: None  # the item counts are fakes
    return TestClient(app)


def _export(tmp_path: Path, **manifest: Any) -> Path:
    d = tmp_path / 'multi'
    (d / 'labels' / 'train').mkdir(parents=True)
    (d / 'manifest.json').write_text(json.dumps(manifest))
    (d / 'class_registry.json').write_text(
        json.dumps({'export_id_map': {str(i): i for i in range(3)}})
    )
    return d


def _check(body: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in body['checks'] if c['name'] == name)


def test_preflight_blocks_the_all_test_export(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    export_dir = _export(
        project_export_root,
        image_count=174,
        split_counts={'train': 0, 'val': 0, 'test': 174},
        class_split_counts=[_class_row(i, n, 0, 0, 35) for i, n in enumerate('abc')],
    )
    body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={
            'dataset_export': {'export_name': export_dir.name},
            'profile': 'medium',
            'include_classes': [0, 1, 2],
        },
    ).json()
    assert _check(body, 'export_not_empty')['severity'] == 'ok'
    splits = _check(body, 'export_splits_nonempty')
    assert splits['severity'] == 'block'
    assert 'train' in splits['message']
    assert _check(body, 'export_class_split_coverage')['severity'] == 'block'
    assert body['blocked'] is True


def test_the_default_spec_judges_only_classes_with_a_checked_object(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    """``{}`` names no class: registry classes nobody labeled (no example in any split) are not
    judged, the same rule Ready to train applies. Here no class has a checked object."""
    export_dir = _export(
        project_export_root,
        image_count=100,
        split_counts={'train': 58, 'val': 6, 'test': 15},
        class_split_counts=[_class_row(i, n, 0, 0, 0) for i, n in enumerate('abc')],
    )
    body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={'dataset_export': {'export_name': export_dir.name}, 'profile': 'medium'},
    ).json()
    assert _check(body, 'export_class_split_coverage')['severity'] == 'ok'
    assert 'nothing to split' in _check(body, 'export_class_split_coverage')['message']


def test_preflight_blocks_a_per_class_gap_on_an_included_class(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    export_dir = _export(
        project_export_root,
        image_count=100,
        split_counts={'train': 58, 'val': 6, 'test': 15},
        class_split_counts=[*BALANCED[:2], _class_row(2, 'gamma', 4, 0, 5)],
    )
    body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={
            'dataset_export': {'export_name': export_dir.name},
            'profile': 'medium',
            'include_classes': [1, 2],
        },
    ).json()
    assert _check(body, 'export_splits_nonempty')['severity'] == 'ok'
    coverage = _check(body, 'export_class_split_coverage')
    assert coverage['severity'] == 'block'
    assert 'gamma' in coverage['message']
    assert 'val' in coverage['message']
    assert body['blocked'] is True

    ok_body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={
            'dataset_export': {'export_name': export_dir.name},
            'profile': 'medium',
            'include_classes': [0, 1],
        },
    ).json()
    assert _check(ok_body, 'export_class_split_coverage')['severity'] == 'ok'


def test_preflight_single_class_export_skips_per_class_coverage(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    d = project_export_root / 'single'
    d.mkdir()
    (d / 'manifest.json').write_text(
        json.dumps(
            {
                'dataset_kind': 'single_class',
                'class_name': 'region',
                'positive_images': 20,
                'image_count': 23,
                'split_counts': {'train': 21, 'val': 0, 'test': 2},
            }
        )
    )
    body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={'dataset_export': {'export_name': d.name}, 'profile': 'medium'},
    ).json()
    assert _check(body, 'export_splits_nonempty')['severity'] == 'block'
    assert _check(body, 'export_class_split_coverage')['severity'] == 'ok'


def test_preflight_warns_about_unlabeled_objects_on_exported_images(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    export_dir = _export(
        project_export_root,
        image_count=34,
        object_count=40,
        split_counts={'train': 27, 'val': 3, 'test': 4},
        class_split_counts=BALANCED,
        require_fully_labeled_images=False,
        unlabeled_items_on_exported_images=7,
        images_with_unlabeled_items=5,
        images_dropped_not_fully_labeled=0,
    )
    body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={'dataset_export': {'export_name': export_dir.name}, 'profile': 'medium'},
    ).json()
    check = _check(body, 'export_unlabeled_objects')
    assert check['severity'] == 'warn'
    assert 'background' in check['message']
    assert '5/34' in check['message']
    assert '7' in check['message']
    assert check['detail']['unlabeled_items_on_exported_images'] == 7
    assert check['detail']['images_with_unlabeled_items'] == 5


def test_preflight_single_class_export_skips_unlabeled_object_check(
    train_client: TestClient, tmp_path: Path, project_export_root: Path
) -> None:
    d = project_export_root / 'single'
    d.mkdir()
    (d / 'manifest.json').write_text(
        json.dumps(
            {
                'dataset_kind': 'single_class',
                'class_name': 'region',
                'positive_images': 20,
                'image_count': 23,
                'split_counts': {'train': 20, 'val': 1, 'test': 2},
            }
        )
    )
    body = train_client.post(
        '/curation/projects/default/train/preflight',
        json={'dataset_export': {'export_name': d.name}, 'profile': 'medium'},
    ).json()
    assert _check(body, 'export_unlabeled_objects')['severity'] == 'ok'

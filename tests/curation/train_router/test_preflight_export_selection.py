"""Preflight export selection: the default current export, an explicit directory and the val-split block."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest
from _export_refs import named_export


if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient


# =============================================================================
# the export is named by a ref; omitted means the current export
# =============================================================================


def test_preflight_defaults_to_the_current_export_when_omitted(
    app_client: TestClient, project_export_root: Path
) -> None:
    named_export(project_export_root, '20260925T000000Z', manifest={'dataset_sha': 'cafe'})
    (project_export_root / 'current').symlink_to(project_export_root / '20260925T000000Z')

    r = app_client.post(
        '/curation/projects/default/train/preflight',
        json={'model_size': 'm', 'profile': 'medium'},
    )

    assert r.status_code == 200, r.text
    out = r.json()
    names = [c['name'] for c in out['checks']]
    assert 'dataset_export' not in names
    # the checks read the current export's own manifest
    assert 'export_manifest' not in names
    assert 'export_not_empty' in names


def test_preflight_reports_a_clear_block_when_no_export_exists_at_all(
    app_client: TestClient, project_export_root: Path
) -> None:
    r = app_client.post(
        '/curation/projects/default/train/preflight',
        json={'model_size': 'm', 'profile': 'medium'},
    )

    assert r.status_code == 200, r.text
    out = r.json()
    assert out['blocked'] is True
    check = next(c for c in out['checks'] if c['name'] == 'dataset_export')
    assert check['severity'] == 'block'
    assert 'export/yolo' in check['message']


def test_preflight_honors_an_explicit_export_over_the_current_one(
    app_client: TestClient, project_export_root: Path
) -> None:
    named_export(project_export_root, 'current_one', manifest={'dataset_kind': 'single_class'})
    (project_export_root / 'current').symlink_to(project_export_root / 'current_one')
    named_export(project_export_root, 'explicit_export', manifest={'image_count': 7})

    r = app_client.post(
        '/curation/projects/default/train/preflight',
        json={
            'dataset_export': {'export_name': 'explicit_export'},
            'model_size': 'm',
            'profile': 'medium',
        },
    )

    assert r.status_code == 200, r.text
    checks = {c['name']: c for c in r.json()['checks']}
    # the multi-class path ran on the explicit export; the single-class one (the current
    # export's kind) would have skipped the label scan
    assert 'all 0 images' in checks['empty_labels']['message']


def _empty_val_report(empty: list[str]) -> Any:
    from src.services.training.preflight_checks import PreflightCheck, PreflightReport

    return PreflightReport(
        blocked=True,
        checks=[
            PreflightCheck(
                name='export_splits_nonempty',
                severity='block',
                message=f'export has 0 images in {empty}',
                detail={'empty_splits': empty},
            )
        ],
    )


@pytest.mark.parametrize('route', ['start', 'start_campaign'])
def test_force_does_not_bypass_empty_val_split(
    app_client: TestClient, project_export_root: Path, route: str
) -> None:
    export = named_export(project_export_root)
    body: dict[str, Any] = (
        {'dataset_export': export, 'profile': 'medium'}
        if route == 'start'
        else {'dataset_export': export, 'runs': [{'profile': 'nano', 'model_size': 'n'}]}
    )
    with patch(
        'src.routers.curation.train.start.run_preflight',
        new=AsyncMock(return_value=_empty_val_report(['val'])),
    ):
        r = app_client.post(f'/curation/projects/default/train/{route}?force=true', json=body)
    assert r.status_code == 422, r.text
    assert r.json()['detail']['error'] == 'empty_val_split'


def test_force_still_bypasses_an_empty_train_only_block(
    app_client: TestClient, project_export_root: Path
) -> None:
    """Only the val split is a hard failure; other blocks stay forceable."""
    body = {'dataset_export': named_export(project_export_root), 'profile': 'medium'}
    with patch(
        'src.routers.curation.train.start.run_preflight',
        new=AsyncMock(return_value=_empty_val_report(['train'])),
    ):
        r = app_client.post('/curation/projects/default/train/start?force=true', json=body)
    assert r.status_code == 201, r.text


def _region_export_without_class_map(root: Path) -> dict[str, Any]:
    """A region export whose region class (``wheel``) no project class is named after: the
    exporter leaves its ``export_id_map`` empty."""
    import json

    ref = named_export(root, 'wheels', manifest={'dataset_kind': 'single_class'})
    (root / 'wheels' / 'class_registry.json').write_text(
        json.dumps(
            {
                'box_source': 'region',
                'dataset_kind': 'single_class',
                'classes': [],
                'export_id_map': {},
                'names': ['wheel'],
            }
        )
    )
    return ref


def test_preflight_blocks_an_export_whose_class_is_not_mapped_by_name(
    app_client: TestClient, project_export_root: Path
) -> None:
    ref = _region_export_without_class_map(project_export_root)
    r = app_client.post(
        '/curation/projects/default/train/preflight',
        json={'dataset_export': ref, 'model_size': 'n', 'profile': 'medium'},
    )
    assert r.status_code == 200, r.text
    check = next(c for c in r.json()['checks'] if c['name'] == 'export_class_map')
    assert check['severity'] == 'block'
    assert "named 'wheel'" in check['message']


@pytest.mark.parametrize('route', ['start', 'start_campaign'])
def test_force_does_not_bypass_an_export_without_a_class_map(
    app_client: TestClient, project_export_root: Path, route: str
) -> None:
    """The trainer cannot write ``class_remap.json`` for such an export and promote refuses a run
    without it, so the run is refused before it is queued, ``force`` or not."""
    ref = _region_export_without_class_map(project_export_root)
    body: dict[str, Any] = (
        {'dataset_export': ref, 'profile': 'medium'}
        if route == 'start'
        else {'dataset_export': ref, 'runs': [{'profile': 'nano', 'model_size': 'n'}]}
    )
    r = app_client.post(f'/curation/projects/default/train/{route}?force=true', json=body)
    assert r.status_code == 422, r.text
    assert r.json()['detail']['error'] == 'export_class_map_missing'
    assert 'wheel' in r.json()['detail']['message']

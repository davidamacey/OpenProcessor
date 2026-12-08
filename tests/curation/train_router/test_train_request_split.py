"""The training routes take a request that names the export; the server builds the run spec.

A client never sends a path, a lineage field or a campaign field: those are 422. A named export
is resolved once under the project's exports folder (``export_not_found`` otherwise), and the
run spec that is queued holds both the ref (what the trainer records) and the local folder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest
from _export_refs import named_export

from src.services.training.preflight_checks import PreflightReport


if TYPE_CHECKING:
    from pathlib import Path
    from types import SimpleNamespace

    from fastapi.testclient import TestClient


TRAIN = '/curation/projects/default/train'
SERVER_ONLY = ('dataset_export_dir', 'project_export_root', 'registry_snapshot_path')
OK_REPORT = PreflightReport(blocked=False, checks=[], summary='ok')


def _no_preflight() -> Any:
    return patch(
        'src.routers.curation.train.start.run_preflight', new=AsyncMock(return_value=OK_REPORT)
    )


def _body(route: str, **fields: Any) -> dict[str, Any]:
    return {**fields, 'runs': [{'profile': 'probe'}]} if route == 'start_campaign' else fields


@pytest.mark.parametrize('route', ['preflight', 'start', 'start_campaign'])
@pytest.mark.parametrize('field', SERVER_ONLY)
def test_a_server_only_field_in_the_body_is_refused(
    app_client: TestClient, project_export_root: Path, route: str, field: str
) -> None:
    ref = named_export(project_export_root)
    body = _body(route, dataset_export=ref, **{field: '/etc'})

    r = app_client.post(f'{TRAIN}/{route}?force=true', json=body)

    assert r.status_code == 422, r.text
    assert field in r.text


@pytest.mark.parametrize('field', ['campaign_id', 'stop_when', 'auto_promote_best', 'dataset_sha'])
def test_a_start_request_has_no_campaign_or_lineage_field(
    app_client: TestClient, project_export_root: Path, field: str
) -> None:
    named_export(project_export_root)

    r = app_client.post(f'{TRAIN}/preflight', json={field: 'x'})

    assert r.status_code == 422, r.text


@pytest.mark.parametrize('route', ['preflight', 'start', 'start_campaign'])
def test_a_ref_that_names_no_export_is_refused_before_anything_is_read(
    app_client: TestClient, project_export_root: Path, route: str
) -> None:
    body = _body(route, dataset_export={'profile_name': 'plates', 'export_name': 'nope'})

    r = app_client.post(f'{TRAIN}/{route}?force=true', json=body)

    assert r.status_code == 422, r.text
    assert r.json()['detail']['error'] == 'export_not_found'
    assert 'plates/nope' in r.json()['detail']['message']
    assert str(project_export_root) not in r.text


@pytest.mark.parametrize('name', ['current', '../x', '/abs', 'a/b'])
def test_a_ref_that_is_not_a_folder_name_is_a_validation_error(
    app_client: TestClient, name: str
) -> None:
    r = app_client.post(f'{TRAIN}/preflight', json={'dataset_export': {'export_name': name}})

    assert r.status_code == 422, r.text
    assert 'export_not_found' not in r.text


def test_a_known_ref_queues_a_run_spec_with_the_ref_and_the_resolved_folder(
    app_client: TestClient, train_fake: SimpleNamespace, project_export_root: Path
) -> None:
    ref = named_export(project_export_root, 'v1', profile='plates')

    with _no_preflight():
        r = app_client.post(f'{TRAIN}/start', json={'dataset_export': ref, 'profile': 'medium'})

    assert r.status_code == 201, r.text
    [(queued, _kwargs)] = train_fake.started
    assert queued.dataset_export.model_dump() == {'profile_name': 'plates', 'export_name': 'v1'}
    assert queued.dataset_export_dir == str(project_export_root / 'plates' / 'v1')
    assert str(project_export_root) not in r.text


def test_a_null_ref_trains_on_the_current_export(
    app_client: TestClient, train_fake: SimpleNamespace, project_export_root: Path
) -> None:
    named_export(project_export_root, '20260925T000000Z')
    (project_export_root / 'current').symlink_to(project_export_root / '20260925T000000Z')

    with _no_preflight():
        r = app_client.post(f'{TRAIN}/start', json={'profile': 'medium'})

    assert r.status_code == 201, r.text
    [(queued, _kwargs)] = train_fake.started
    assert queued.dataset_export.model_dump() == {
        'profile_name': None,
        'export_name': '20260925T000000Z',
    }
    assert queued.dataset_export_dir == str(project_export_root / '20260925T000000Z')


def test_a_null_ref_with_no_current_export_leaves_the_spec_without_one(
    app_client: TestClient, train_fake: SimpleNamespace, project_export_root: Path
) -> None:
    with _no_preflight():
        r = app_client.post(f'{TRAIN}/start?force=true', json={'profile': 'medium'})

    assert r.status_code == 201, r.text
    [(queued, _kwargs)] = train_fake.started
    assert (queued.dataset_export, queued.dataset_export_dir) == (None, None)


def test_a_campaign_resolves_its_export_once_for_the_preflight_and_every_run(
    app_client: TestClient, train_fake: SimpleNamespace, project_export_root: Path
) -> None:
    ref = named_export(project_export_root, 'v1')
    probe: list[Any] = []

    async def capture(spec: Any, _session: Any) -> PreflightReport:
        probe.append(spec)
        return OK_REPORT

    with patch('src.routers.curation.train.start.run_preflight', new=capture):
        r = app_client.post(
            f'{TRAIN}/start_campaign',
            json={'dataset_export': ref, 'runs': [{'profile': 'nano'}, {'profile': 'medium'}]},
        )

    assert r.status_code == 201, r.text
    [dataset] = train_fake.campaign_datasets
    assert dataset.ref.export_name == 'v1'
    assert dataset.folder == str(project_export_root / 'v1')
    assert [s.dataset_export_dir for s in probe] == [dataset.folder]

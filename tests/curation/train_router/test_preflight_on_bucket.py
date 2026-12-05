"""The training preflight with the store on a bucket: the checks read a labels-only copy of the
export, and the scratch folder of that copy is gone when the report is built, also after a failure."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from fixtures.fake_bucket import FakeBucketClient, files_under, use_bucket_store

from src.services.training import preflight_run


if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

BASE = 'projects/1/derived/exports'
ROUTE = '/curation/projects/default/train/preflight'
BODY = {'dataset_export': {'export_name': 'e1'}, 'model_size': 'm', 'profile': 'medium'}


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FakeBucketClient, Path]:
    client, scratch = use_bucket_store(monkeypatch, tmp_path)
    client.put(f'{BASE}/e1/manifest.json', json.dumps({'dataset_kind': 'multi_class'}).encode())
    client.put(f'{BASE}/e1/data.yaml', b'names: [a]\n')
    client.put(f'{BASE}/e1/class_registry.json', json.dumps({'export_id_map': {'0': 0}}).encode())
    for split, stem in (('train', 'a'), ('val', 'b')):
        client.put(f'{BASE}/e1/labels/{split}/{stem}.txt', b'0 0.5 0.5 0.2 0.2\n')
        client.put(f'{BASE}/e1/images/{split}/{stem}.jpg', b'jpeg')
    return client, scratch


def _checks(client: TestClient, body: dict) -> dict[str, dict]:
    response = client.post(ROUTE, json=body)
    assert response.status_code == 200, response.text
    return {c['name']: c for c in response.json()['checks']}


def test_the_checks_run_on_the_labels_of_the_export_and_not_its_pictures(
    app_client: TestClient, bucket: tuple[FakeBucketClient, Path]
) -> None:
    client, _scratch = bucket

    checks = _checks(app_client, BODY)

    assert checks['empty_labels']['severity'] == 'ok'
    assert 'all 2 images have at least one label row' in checks['empty_labels']['message']
    assert 'export_manifest' not in checks  # the manifest was read
    assert not any(key.endswith('.jpg') for key in client.downloads)


def test_the_scratch_folder_is_gone_after_the_report(
    app_client: TestClient, bucket: tuple[FakeBucketClient, Path]
) -> None:
    _client, scratch = bucket

    _checks(app_client, BODY)

    assert files_under(scratch) == []
    assert not any((scratch / 'jobs').iterdir())


def test_the_scratch_folder_is_gone_when_a_check_fails(
    app_client: TestClient,
    bucket: tuple[FakeBucketClient, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client, scratch = bucket

    async def broken(*_args: object, **_kwargs: object) -> tuple[list, list]:
        raise RuntimeError('a check failed')

    monkeypatch.setattr(preflight_run, '_multi_class_data_checks', broken)

    with pytest.raises(RuntimeError, match='a check failed'):
        app_client.post(ROUTE, json=BODY)

    assert files_under(scratch) == []
    assert not any((scratch / 'jobs').iterdir())


def test_the_current_export_is_found_through_the_pointer_object(
    app_client: TestClient, bucket: tuple[FakeBucketClient, Path]
) -> None:
    client, _scratch = bucket
    client.put(f'{BASE}/current.json', json.dumps({'target': 'e1'}).encode())

    checks = _checks(app_client, {'model_size': 'm', 'profile': 'medium'})

    assert 'dataset_export' not in checks
    assert checks['empty_labels']['severity'] == 'ok'


def test_an_export_the_bucket_does_not_hold_is_refused_with_its_name(
    app_client: TestClient, bucket: tuple[FakeBucketClient, Path]
) -> None:
    response = app_client.post(
        ROUTE,
        json={'dataset_export': {'export_name': 'nope'}, 'model_size': 'm', 'profile': 'medium'},
    )

    assert response.status_code == 422, response.text
    assert response.json()['detail']['error'] == 'export_not_found'

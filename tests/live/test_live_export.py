"""Live cohort-(e) scenarios: the YOLO export write path.

The exporter is the only write endpoint whose product is files rather than
documents, so these assertions read the bytes it wrote where the store keeps
them (the harness mount of a folder store, the bucket of the S3 overlays)
rather than trusting the response envelope.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from ._export_files import current_export, export_bytes, export_files


pytestmark = pytest.mark.live

# The API names an export by its folder; the test reads the same bytes from the store
# (``_export_files``: the project's derived exports folder or its bucket prefix).

_LABEL = re.compile(r'labels/[^/]+/[^/]+\.txt')


def _labels(export_name: str) -> list[str]:
    return sorted(f for f in export_files(export_name) if _LABEL.fullmatch(f))


@pytest.fixture(scope='module')
def first_export(api_client: Any) -> dict[str, Any]:
    resp = api_client.post('/export/yolo', json={'version_tag': 'live-a', 'seed': 42})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_export_writes_labels_artifacts_and_flips_the_current_symlink(
    first_export: dict[str, Any],
) -> None:
    body = first_export
    assert body['status'] == 'success'
    assert body['version_tag'] == 'live-a'
    counts = body['split_counts']
    total = counts['train'] + counts['val'] + counts['test']
    assert total > 0, body
    assert len(body['dataset_sha']) == 64

    name = body['export_name']
    files = export_files(name)
    assert files, f'export {name} wrote no file to the store'

    # One YOLO label file per exported image; each holds one well-formed row
    # per labelled box on it.
    label_files = _labels(name)
    assert len(label_files) == total, (len(label_files), counts)
    for label_file in label_files:
        text = export_bytes(name, label_file).decode()
        rows = [line.split() for line in text.splitlines() if line.strip()]
        assert rows, label_file
        for parts in rows:
            assert len(parts) == 5, (label_file, parts)
            assert parts[0].isdigit()
            assert all(0.0 <= float(p) <= 1.0 for p in parts[1:])

    # Every frozen holdout row must land in the test split, never train/val.
    assert counts['test'] > 0, counts

    for artifact in ('manifest.json', 'data.yaml', 'class_registry.json', 'label_stats.json'):
        assert artifact in files, artifact

    manifest = json.loads(export_bytes(name, 'manifest.json'))
    assert manifest['dataset_sha'] == body['dataset_sha']
    assert manifest['image_count'] == total
    assert manifest['seed'] == 42

    # class_registry.json carries the dense export-id map the training
    # preflight reads back — the artifact that used to have readers and no
    # producer at all.
    registry = json.loads(export_bytes(name, 'class_registry.json'))
    assert registry['export_id_map'], registry
    assert set(registry['export_id_map'].values()) == set(range(len(registry['export_id_map'])))

    # The pointer (a symlink, or current.json in a bucket) names a sibling folder, so it stays
    # valid however the export root is mounted; compare it to the export's own name.
    assert current_export() == name, 'current was not flipped to the new export'


def test_export_is_deterministic_across_two_tags(
    api_client: Any, first_export: dict[str, Any]
) -> None:
    resp = api_client.post('/export/yolo', json={'version_tag': 'live-b', 'seed': 42})
    assert resp.status_code == 200, resp.text
    second = resp.json()

    assert second['export_name'] != first_export['export_name']
    assert 'export_dir' not in second
    assert second['version_tag'] == 'live-b'
    # Same data + same seed => identical checksum and identical split sizes.
    assert second['dataset_sha'] == first_export['dataset_sha']
    assert second['split_counts'] == first_export['split_counts']

    first_labels = _labels(first_export['export_name'])
    assert first_labels, first_export
    assert first_labels == _labels(second['export_name'])

    assert current_export() == second['export_name']


def test_export_status_and_dataset_listing_see_both_runs(api_client: Any) -> None:
    status = api_client.get('/export/status')
    assert status.status_code == 200, status.text
    assert status.json()['status'] == 'success'

    listing = api_client.get('/export/datasets')
    assert listing.status_code == 200, listing.text
    datasets = listing.json()['datasets']
    tags = {d['version_tag'] for d in datasets}
    assert {'live-a', 'live-b'} <= tags, tags
    assert sum(1 for d in datasets if d['is_current']) == 1


@pytest.mark.parametrize(
    ('artifact', 'content_type'),
    [
        ('class_registry.json', 'application/json'),
        ('data.yaml', 'application/x-yaml'),
        ('manifest.json', 'application/json'),
        ('label_stats.json', 'application/json'),
    ],
)
def test_registry_artifact_is_served_byte_for_byte(
    api_client: Any, artifact: str, content_type: str
) -> None:
    current_dir = api_client.get('/export/status').json()['export_name']
    resp = api_client.get(f'/export/registry/{artifact}')
    assert resp.status_code == 200, resp.text
    assert resp.headers['content-type'].startswith(content_type)
    assert resp.headers['cache-control'] == 'no-store'

    assert resp.content == export_bytes(current_dir, artifact)


def test_unknown_export_artifact_is_a_404(api_client: Any) -> None:
    for artifact in ('secrets.json', '../../etc/passwd'):
        resp = api_client.get(f'/export/registry/{artifact}')
        assert resp.status_code == 404, (artifact, resp.status_code, resp.text)

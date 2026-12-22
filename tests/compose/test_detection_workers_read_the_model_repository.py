"""Every service that asks the engine for detections mounts the model repository read-only.

A detector's score floor and class names are read from its folder (``src/services/models/suppression.py``,
``src/utils/class_names.py``). A worker without the mount asked for no floor, so a phone's photo was stored with
about 200 objects, nearly all with a score near zero.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from compose._helpers import _load_yaml


ROOT = Path(__file__).resolve().parents[2]
MODELS = '/app/models'

DETECTION_SERVICES = (
    'api-py',  # ingest routes, uploads, the region profile test
    'jobs-worker',  # reprocess, bulk ingest, dataset import
    'phone-ingest-worker',  # the photos and clips of a phone
    'library-worker',  # the plate passes over photos and videos, stills sent to a project
    'curation-detection-worker',  # the region cascade
)


def _mounts(rel: str, service: str) -> dict[str, list[str]]:
    services = _load_yaml(ROOT / rel)['services']
    return {
        v.rsplit(':/', 1)[1].split(':')[0]: v.rsplit(':/', 1)[1].split(':')[1:]
        for v in services[service]['volumes']
        if isinstance(v, str)
    }


@pytest.mark.parametrize('service', DETECTION_SERVICES)
def test_a_service_that_detects_mounts_the_model_repository(service: str) -> None:
    assert MODELS.lstrip('/') in _mounts('docker-compose.yml', service)


@pytest.mark.parametrize(
    'service', ['phone-ingest-worker', 'library-worker', 'curation-detection-worker']
)
def test_a_worker_that_only_reads_it_cannot_write_it(service: str) -> None:
    assert _mounts('docker-compose.yml', service).get(MODELS.lstrip('/')) == ['ro']


def test_the_home_layout_mounts_it_in_its_one_container() -> None:
    assert MODELS.lstrip('/') in _mounts('deploy/compose/docker-compose.home.yml', 'api')


def test_every_worker_of_the_chart_mounts_it() -> None:
    templates = ROOT / 'deploy/helm/openprocessor/templates'
    helpers = (templates / '_helpers.tpl').read_text(encoding='utf-8')
    mounts = helpers.split('define "op.commonMounts"', 1)[1].split('{{- end }}', 1)[0]
    assert f'mountPath: {MODELS}' in mounts
    workers = (templates / 'workers.yaml').read_text(encoding='utf-8')
    assert workers.count('include "op.commonMounts"') == workers.count('volumeMounts:')

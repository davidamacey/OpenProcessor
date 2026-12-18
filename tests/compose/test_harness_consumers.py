"""The live harness consumes every queue the main compose routes.

A job on a queue with no consumer stays `queued` forever, and a queued `cluster_run` makes the
assist loop refuse to start (`clustering_running`). Docs:
https://docs.celeryq.dev/en/stable/reference/cli.html#celery-worker (``-Q``).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from compose.test_consumers_after_b2 import consumers
from src.config.queue import TaskQueues


HARNESS = Path(__file__).resolve().parents[2] / 'docker' / 'test' / 'compose.yml'

# Every queue the main compose routes: a job (or a beat tick) sent to a queue the harness does not
# consume would stay `queued` forever, and tests/live/test_queue_delivery.py proves each one.
NEEDED = TaskQueues.ALL


def test_the_harness_has_a_consumer_for_every_queue_the_live_checks_use() -> None:
    services = yaml.safe_load(HARNESS.read_text(encoding='utf-8'))['services']
    found = consumers(services)
    assert [q for q in NEEDED if q not in found] == []


def test_the_harness_beat_is_restarted_after_it_exits() -> None:
    """Beat exits when it loses its database lock connection (a database restart), so that the
    lock is released; the supervisor starts it again. Without the policy no reaper tick ever runs
    after a database restart and a job whose lease expired stays `running`."""
    services = yaml.safe_load(HARNESS.read_text(encoding='utf-8'))['services']
    assert services['jobs-beat'].get('restart') == 'unless-stopped'


def test_the_export_consumer_is_the_export_image_running_the_products_handler_with_no_card() -> (
    None
):
    """``POST /models/upload`` only stages the file: the restricted load, the conversion and the class-name
    check run in the ``model_export`` job, which needs PyTorch (the export image). A harness consumer on the
    API image could only answer for it."""
    services = yaml.safe_load(HARNESS.read_text(encoding='utf-8'))['services']
    worker = services['export-worker']
    assert worker['build']['target'] == 'export'
    assert worker['command'].startswith('celery -A export_consumer:app worker -Q gpu_export ')
    assert 'deploy' not in worker, 'the conversion runs on the CPU'
    module = (HARNESS.parent / 'export_consumer.py').read_text(encoding='utf-8')
    assert "importlib.import_module('export.export_tasks')" in module
    assert "register_job('model_export'" not in module, 'the product registers its own handler'
    fakes = (HARNESS.parent / 'fake_consumers.py').read_text(encoding='utf-8')
    assert 'model_export' not in fakes
    assert 'promote' not in fakes


def test_the_api_and_the_export_consumer_share_the_uploaded_weights() -> None:
    """The API stages an upload in ``/app/pytorch_models`` and the job reads it there, in another container
    (docker-compose.yml mounts one folder in ``api-py`` and ``model-export-worker``); the built-image overlay
    replaces the volume lists, so it names the folder too."""
    mount = '${VERIFY_DATA_DIR:-./verify-data}/pytorch_models:/app/pytorch_models'
    for path in (HARNESS, HARNESS.parent / 'compose.built.yml'):
        services = yaml.safe_load(_plain(path.read_text(encoding='utf-8')))['services']
        for name in ('api', 'export-worker'):
            assert mount in services[name]['volumes'], f'{path.name} {name}'
    init = ' '.join(
        yaml.safe_load(HARNESS.read_text(encoding='utf-8'))['services']['verify-data-init'][
            'entrypoint'
        ]
    )
    assert ' /verify-data/pytorch_models ' in init, (
        'made and owned by uid 1000 before Docker makes it as root'
    )


def _plain(text: str) -> str:
    """Compose's merge tags (``!override``, ``!reset``) are not YAML tags PyYAML knows."""
    return text.replace('!override', '').replace('!reset null', '')

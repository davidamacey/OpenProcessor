"""The probe worker: the one consumer of queue ``gpu_probe`` (lane A2 of the image chapter).

The probe job is the only job of the API image's general ``jobs`` queue that runs a PyTorch model, so it
has its own queue and a worker on the ML image in the ``curation`` profile. Docs:
https://docs.celeryq.dev/en/stable/userguide/routing.html (a worker takes only the queues named with ``-Q``),
https://docs.docker.com/compose/how-tos/profiles/ (a service with ``profiles`` starts only with one of them),
https://docs.docker.com/compose/how-tos/gpu-support/ (device reservations). Static parse of the compose files;
no Docker runs.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services
from compose.test_consumers_after_b2 import consumers
from compose.test_store_volume import env, mounts
from src.config.job_kinds import KINDS
from src.config.queue import QUEUE_PROFILE, TaskQueues


WORKER = 'curation-probe-worker'
HARNESS_WORKER = 'probe-worker'
HARNESS = REPO_ROOT / 'docker' / 'test' / 'compose.yml'


def _command(service: dict[str, Any]) -> str:
    cmd = service.get('command') or ''
    return cmd if isinstance(cmd, str) else ' '.join(str(c) for c in cmd)


def test_the_probe_kind_is_the_only_one_on_the_probe_queue() -> None:
    assert [k.name for k in KINDS.values() if k.queue == TaskQueues.GPU_PROBE] == ['probe']


def test_the_probe_queue_has_exactly_one_consumer_in_the_deploy_file_and_in_the_harness() -> None:
    assert consumers(_services())[TaskQueues.GPU_PROBE] == {WORKER}
    assert consumers(_load_yaml(HARNESS)['services'])[TaskQueues.GPU_PROBE] == {HARNESS_WORKER}


def test_no_other_worker_consumes_the_probe_queue_and_the_jobs_worker_keeps_only_jobs() -> None:
    found = consumers(_services())
    assert [q for q, names in found.items() if WORKER in names] == [TaskQueues.GPU_PROBE]
    assert [q for q, names in found.items() if 'jobs-worker' in names] == [TaskQueues.JOBS]


def test_the_worker_runs_the_documented_command() -> None:
    assert _command(_services()[WORKER]) == (
        'celery -A src.tasks.app worker -Q gpu_probe -c 1 --max-tasks-per-child=20 '
        '--hostname gpu_probe@%h -E'
    )


def test_the_worker_is_in_the_curation_profile_like_its_queue() -> None:
    assert _services()[WORKER]['profiles'] == ['curation']
    assert QUEUE_PROFILE[TaskQueues.GPU_PROBE] == 'curation'


def test_the_worker_runs_on_the_ml_image() -> None:
    image = _services()[WORKER]['image']
    assert image.startswith('${OP_ML_IMAGE:-')
    assert '/openprocessor-ml:' in image


def test_the_worker_is_hardened_and_not_root() -> None:
    svc = _services()[WORKER]
    assert svc['init'] is True
    assert svc['cap_drop'] == ['ALL']
    assert 'no-new-privileges:true' in svc['security_opt']
    assert 'user' not in svc
    assert not svc.get('privileged')


def test_the_worker_reserves_one_card_like_the_export_worker() -> None:
    reservation = _services()[WORKER]['deploy']['resources']['reservations']
    assert reservation['devices'] == [
        {'driver': 'nvidia', 'device_ids': ['${API_GPU_ID:-0}'], 'capabilities': ['gpu']}
    ]


def test_the_health_check_asks_the_pool_of_its_own_queue() -> None:
    test = _services()[WORKER]['healthcheck']['test']
    assert test[-2].endswith('celery_pool_healthcheck.py')
    assert test[-1] == TaskQueues.GPU_PROBE
    assert f'--hostname {TaskQueues.GPU_PROBE}@%h' in _command(_services()[WORKER])


def test_the_worker_has_what_the_probe_job_reads() -> None:
    """Each line names the code that reads it: the job's database rows and queue, the photo path of the
    crops (``derived_files.crop_store_keys``), the photo file (``probe_predictions._resolve_image``), the
    weights under the state volume and the card order of ``probe_job.run_probe``."""
    svc = _services()[WORKER]
    found = env(svc)
    for key in (
        'OP_DB_APP_PASSWORD_FILE',
        'OP_QUEUE_PASSWORD_FILE',
        'OP_PHOTO_PATH_URL',
        'OP_STORAGE_URL',
        'OP_SOURCE_ROOT',
        'OP_TRAIN_GPU_ORDER',
        'OP_GPU_ARBITER_CONTAINERS',
        'REMAP_SIGTERM',
    ):
        assert key in found, key
    assert found['OP_PHOTO_PATH_URL'] == 'http://api:8001'
    targets = mounts(svc)
    assert targets['/var/lib/openprocessor']['source'] == 'openprocessor-state'
    assert targets['/data/store']['read_only']
    assert targets['/data/source']['read_only']
    assert targets['/run/secrets/op_pg/app_password']['read_only']
    assert targets['/run/secrets/op_valkey/password']['read_only']


def test_the_worker_holds_no_secret_the_probe_never_reads() -> None:
    svc = _services()[WORKER]
    targets = set(mounts(svc))
    assert not {t for t in targets if t.endswith(('vector_password', 'owner_password'))}
    assert '/run/secrets/op_vlm' not in targets
    assert not [t for t in targets if t.startswith('/app/')], 'no source mount in the deploy file'
    assert not any(re.search(r'DOCKER|docker\.sock', str(v)) for v in svc.get('volumes') or [])


def test_the_jobs_worker_no_longer_reserves_a_card() -> None:
    """The probe was the only job of the ``jobs`` queue that claimed or used a card
    (``claim_cards`` is called only in ``probe_job.run_probe``)."""
    assert 'devices' not in str(_services()['jobs-worker'].get('deploy', {}))


def test_the_harness_consumes_the_probe_queue_with_the_fake_handler_and_no_card() -> None:
    svc = _load_yaml(HARNESS)['services'][HARNESS_WORKER]
    assert '-Q gpu_probe' in _command(svc)
    assert 'fake_consumers:app' in _command(svc)
    assert 'deploy' not in svc


def test_the_fake_consumers_register_the_probe_kind() -> None:
    text = (REPO_ROOT / 'docker' / 'test' / 'fake_consumers.py').read_text()
    assert re.search(r"FAKE_KINDS = \([^)]*'probe'", text)


@pytest.mark.parametrize('name', [WORKER])
def test_the_worker_stops_gracefully(name: str) -> None:
    svc = _services()[name]
    assert 'REMAP_SIGTERM=SIGQUIT' in svc['environment']
    assert int(re.sub(r'\D', '', svc['stop_grace_period'].split(':-')[-1])) > 30

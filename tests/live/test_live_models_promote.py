"""Live: model upload, re-export and promote, to the depth the harness allows.

What is real: the upload route, the ``model_export`` job and its status, and the job's whole handler in
the harness's ``export-worker``, which is the export image on the CPU (``docker/test/export_consumer.py``):
the restricted load of the checkpoint (Ultralytics' loader, on a tiny untrained detector the test builds
inside that image), the native conversion verified against PyTorch, the placement in the model repository,
the class-name check, the ``models`` registry version and the load into the engine's stub; and the promote
route's gates against a run the fake trainer finished. What is not: a served model's answers (the engine
is the stub). The promote success path is ``test_live_train_promote.py``. The uploads here are also the
``gpu_export`` queue's delivery check (``test_queue_delivery.PROVED_ELSEWHERE``).
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from ._compose import psql, service_hostnames
from .conftest import API_PREFIX, VERIFY_DATA_DIR, compose, wait_for_state


pytestmark = pytest.mark.live

TERMINAL_EXPORT = ('completed', 'failed', 'cancelled')
# The one service with PyTorch and Ultralytics: it builds the checkpoints and runs the export jobs.
EXPORT_WORKER = 'export-worker'
# A YOLO checkpoint with no download: build from the architecture file and save.
_BUILD_TINY_CHECKPOINT = 'from ultralytics import YOLO; m = YOLO("yolo11n.yaml"); m.save("/verify-data/images/{name}.pt")'
# Two classes whose names fold to one registry class (`car` and `Car`): class identity is the name.
_BUILD_FOLDING_CHECKPOINT = (
    'import torch; from ultralytics.nn.tasks import DetectionModel; '
    'm = DetectionModel("yolo11n.yaml", nc=2, verbose=False); m.names = {{0: "car", 1: "Car"}}; '
    'torch.save({{"model": m, "train_args": {{"imgsz": 64}}}}, "/verify-data/images/{name}.pt")'
)


@pytest.fixture(scope='module')
def tiny_checkpoint() -> bytes:
    name = f'tiny{uuid.uuid4().hex[:6]}'
    proc = compose(
        'exec',
        '-T',
        EXPORT_WORKER,
        'python3',
        '-c',
        _BUILD_TINY_CHECKPOINT.format(name=name),
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    path = VERIFY_DATA_DIR / 'images' / f'{name}.pt'
    try:
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


@pytest.fixture(scope='module')
def folding_checkpoint() -> bytes:
    name = f'fold{uuid.uuid4().hex[:6]}'
    proc = compose(
        'exec',
        '-T',
        EXPORT_WORKER,
        'python3',
        '-c',
        _BUILD_FOLDING_CHECKPOINT.format(name=name),
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    path = VERIFY_DATA_DIR / 'images' / f'{name}.pt'
    try:
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


def _export(api: Any, task_id: str) -> dict[str, Any]:
    def fetch() -> dict[str, Any]:
        resp = api.get(f'/models/export/{task_id}')
        assert resp.status_code == 200, resp.text
        return resp.json()

    return wait_for_state(fetch, lambda t: t['status'] in TERMINAL_EXPORT, timeout=120)


def test_upload_refuses_a_file_that_is_not_a_checkpoint(api: Any) -> None:
    exports_before = api.get('/models/exports').json()
    not_pt = api.post(
        '/models/upload',
        files={'file': ('weights.bin', b'x' * 4000)},
        data={'purpose': 'live test'},
    )
    assert not_pt.status_code == 400, not_pt.text
    junk = api.post(
        '/models/upload',
        files={'file': ('junk.pt', b'this is not a checkpoint' * 100)},
        data={'purpose': 'live test'},
    )
    assert junk.status_code == 400, junk.text
    assert api.get('/models/exports').json() == exports_before, 'a refused upload queued a job'


def test_upload_validates_queues_and_completes_through_the_worker(
    api: Any, tiny_checkpoint: bytes
) -> None:
    name = f'live_up_{uuid.uuid4().hex[:6]}'
    resp = api.post(
        '/models/upload',
        files={'file': (f'{name}.pt', tiny_checkpoint)},
        data={'purpose': 'live test', 'served_name': name, 'auto_load': 'false'},
    )
    assert resp.status_code == 200, resp.text
    started = resp.json()
    assert started['served_name'] == name
    assert started['status'] == 'pending'

    task = _export(api, started['task_id'])
    assert task['status'] == 'completed', task
    assert task['served_name'] == name
    # The validator read the checkpoint: the class names of the architecture's default dataset.
    assert task['num_classes'] == 80, task
    assert task['frame_engine_loaded'] is False
    assert started['task_id'] in {t['task_id'] for t in api.get('/models/exports').json()}
    # The job ran once, on the `gpu_export` consumer and no other worker.
    owners = psql(f"SELECT owner FROM job_attempts WHERE job_id = '{started['task_id']}'::uuid")
    assert owners.count(':') == 1, owners
    assert owners.split(':')[0] in service_hostnames(EXPORT_WORKER), owners

    # A re-export of the stored weights is another job on the same worker.
    again = api.post(f'/models/{name}/export', json={'auto_load': False})
    assert again.status_code == 200, again.text
    assert again.json()['task_id'] != started['task_id']
    assert _export(api, again.json()['task_id'])['status'] == 'completed'


def test_a_checkpoint_whose_class_names_fold_together_is_refused_and_places_nothing(
    api: Any, folding_checkpoint: bytes
) -> None:
    name = f'live_fold_{uuid.uuid4().hex[:6]}'
    resp = api.post(
        '/models/upload',
        files={'file': (f'{name}.pt', folding_checkpoint)},
        data={'purpose': 'live test', 'served_name': name, 'auto_load': 'false'},
    )
    assert resp.status_code == 200, resp.text

    task = _export(api, resp.json()['task_id'])

    assert task['status'] == 'failed', task
    assert task['error_code'] == 'class_names_invalid', task
    assert "'Car'" in task['error'], task
    listed = {m['name'] for m in api.get('/models/').json()['models']}
    assert name not in listed, 'a refused upload left a model in the repository'


def test_a_finished_upload_serves_the_engines_sentence_when_the_load_was_refused(
    api: Any, tiny_checkpoint: bytes
) -> None:
    name = f'live_load_{uuid.uuid4().hex[:6]}'
    resp = api.post(
        '/models/upload',
        files={'file': (f'{name}.pt', tiny_checkpoint)},
        data={'purpose': 'live test', 'served_name': name, 'auto_load': 'true'},
    )
    assert resp.status_code == 200, resp.text

    task = _export(api, resp.json()['task_id'])

    assert task['status'] == 'completed', task
    if task['frame_engine_loaded']:
        assert task['load_message'] is None, task
    else:
        assert task['load_message'], 'a refused load must say why'


def test_export_refuses_a_bad_name_and_an_unknown_model(api: Any) -> None:
    assert api.post('/models/Bad Name/export', json={}).status_code in (400, 404, 422)
    unknown = api.post(f'/models/never_{uuid.uuid4().hex[:6]}/export', json={})
    assert unknown.status_code == 404, unknown.text


def finished_run(api: Any) -> str:
    exported = api.post(f'{API_PREFIX}/projects/default/export/yolo', json={'version_tag': 'promo'})
    assert exported.status_code == 200, exported.text
    started = api.post(
        f'{API_PREFIX}/projects/default/train/start',
        params={'force': True},
        json={
            'dataset_export': {'export_name': exported.json()['export_name']},
            'model_size': 'n',
            'profile': 'probe',
            'cuda_visible_devices': '0',
        },
    )
    assert started.status_code == 201, started.text
    job_id = started.json()['job_id']
    state = wait_for_state(
        lambda: api.get(f'{API_PREFIX}/projects/default/train/status/{job_id}').json(),
        lambda s: bool(s) and s.get('state') == 'finished',
        timeout=120,
    )
    assert state['state'] == 'finished', state
    return str(job_id)


def test_promote_is_gated_below_the_score_bar(api: Any) -> None:
    job_id = finished_run(api)
    base = f'{API_PREFIX}/projects/default/train'
    body = {'served_name': f'promoted_{uuid.uuid4().hex[:6]}'}

    gated = api.post(f'{base}/promote/{job_id}', json=body)
    assert gated.status_code == 422, gated.text
    detail = gated.json()['detail']
    assert detail['failures'], detail
    assert detail['force_allowed'] is True, detail
    manifest = api.get(f'{base}/manifest/{job_id}').json()
    assert manifest.get('promoted_to') is None, manifest

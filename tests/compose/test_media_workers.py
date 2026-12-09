"""The two media workers (video remux and the storyboard's NVDEC key frames, GPU transcode): one consumer per
queue, the api image, the media card on both workers (``MEDIA_GPU_ID``), no profile, no env_file, the store read-write and every
source read-only (INTERFACE.md section 15.4).

Docs: https://docs.docker.com/compose/how-tos/gpu-support/ (device reservations),
https://docs.celeryq.dev/en/stable/userguide/workers.html#concurrency (one pool per worker),
https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html
(``NVIDIA_DRIVER_CAPABILITIES``). Static parse of the compose files; no Docker runs.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from compose._helpers import REPO_ROOT, _load_yaml, _services
from compose.test_store_volume import env, mounts
from src.config.queue import QUEUE_PROFILE, TaskQueues


REMUX = 'media-remux-worker'
TRANSCODE = 'media-transcode-worker'
WORKERS = {REMUX: TaskQueues.MEDIA_REMUX, TRANSCODE: TaskQueues.MEDIA_TRANSCODE}
HARNESS = REPO_ROOT / 'docker' / 'test' / 'compose.yml'
DEV = REPO_ROOT / 'docker-compose.dev.yml'
# The only read-write mounts: the prepared versions go to the store, the state volume is the
# library worker's own.
WRITABLE_TARGETS = {'/data/store', '/var/lib/openprocessor'}
CUDA_CACHE_PATH = '/home/appuser/.nv/ComputeCache'
CUDA_CACHE_VOLUME = 'openprocessor-cuda-cache'


def _command(service: dict[str, Any]) -> str:
    cmd = service.get('command') or ''
    return cmd if isinstance(cmd, str) else ' '.join(str(c) for c in cmd)


def _queues(service: dict[str, Any]) -> set[str]:
    match = re.search(r'(?:-Q|--queues)[= ]\s*([\w,]+)', _command(service))
    return set(match.group(1).split(',')) if match else set()


def _consumers(services: dict[str, dict[str, Any]], queue: str) -> list[str]:
    return sorted(
        name
        for name, svc in services.items()
        if ' worker ' in f' {_command(svc)} ' and queue in _queues(svc)
    )


@pytest.mark.parametrize('queue', sorted(WORKERS.values()))
def test_each_media_queue_has_exactly_one_consumer(queue: str) -> None:
    expected = [n for n, q in WORKERS.items() if q == queue]
    assert _consumers(_services(), queue) == expected
    assert _consumers(_load_yaml(HARNESS)['services'], queue) == expected


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_a_media_worker_consumes_only_its_own_queue_and_is_always_up(name: str) -> None:
    svc = _services()[name]
    assert _queues(svc) == {WORKERS[name]}
    assert 'profiles' not in svc
    assert QUEUE_PROFILE[WORKERS[name]] == 'core'
    assert f'--hostname {WORKERS[name]}@%h' in _command(svc)


def test_the_concurrency_of_each_worker_is_its_own_setting() -> None:
    assert '-c ${OP_MEDIA_REMUX_CONCURRENCY:-2} ' in _command(_services()[REMUX])
    assert '-c ${OP_MEDIA_TRANSCODE_CONCURRENCY:-1} ' in _command(_services()[TRANSCODE])


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_both_workers_use_the_api_image_and_the_dev_overlay_builds_the_same_target(
    name: str,
) -> None:
    """ffmpeg lives in the api image (the `media` target is folded into it), so a media worker is
    one more service of the one worker image."""
    image = _services()[name]['image']
    assert image == _services()['jobs-worker']['image']
    assert image.startswith('${OP_API_IMAGE:-')
    assert '/openprocessor:' in image
    assert 'openprocessor-media' not in image
    build = _load_yaml(DEV)['services'][name]['build']
    assert build['target'] == 'api'


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_a_media_worker_parses_untrusted_files_without_the_env_file(name: str) -> None:
    svc = _services()[name]
    assert 'env_file' not in svc
    assert not any('PASSWORD' in k and not k.endswith('_FILE') for k in env(svc))
    assert svc['cap_drop'] == ['ALL']
    assert 'no-new-privileges:true' in svc['security_opt']


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_a_media_worker_keeps_the_cuda_jit_cache_in_a_named_volume(name: str) -> None:
    """The cache path sits in the container's writable layer, so a create, recreate or upgrade
    started cold and the first HDR clip after it paid the 4 s driver compile. A named volume at the
    cache path survives the container (https://docs.docker.com/engine/storage/volumes/). Both
    workers run the CUDA filters (the transcode's chain and the storyboard's), so both mount it."""
    cache = env(_services()[name])['CUDA_CACHE_PATH']
    found = mounts(_services()[name])
    assert found[cache] == {'source': CUDA_CACHE_VOLUME, 'read_only': False, 'subpath': None}
    assert CUDA_CACHE_VOLUME in _load_yaml(REPO_ROOT / 'docker-compose.yml')['volumes']


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_every_mount_but_the_store_and_the_state_is_read_only(name: str) -> None:
    found = mounts(_services()[name])
    assert found['/data/store'] == {
        'source': 'openprocessor-store',
        'read_only': False,
        'subpath': None,
    }
    assert found['/data/source']['read_only']
    open_targets = {t for t, m in found.items() if not m['read_only']}
    assert open_targets == WRITABLE_TARGETS | {CUDA_CACHE_PATH}


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_a_media_worker_reserves_the_media_card_with_the_video_capability(name: str) -> None:
    """Every video decode is NVDEC and every encode NVENC (``video/gpu_media.py``); the remux queue's storyboard
    job decodes key frames on the card, so its worker holds the same card as the transcode worker."""
    svc = _services()[name]
    devices = svc['deploy']['resources']['reservations']['devices']
    assert len(devices) == 1
    assert devices[0]['driver'] == 'nvidia'
    assert devices[0]['device_ids'] == ['${MEDIA_GPU_ID:-0}']
    assert devices[0]['capabilities'] == ['gpu']
    assert env(svc)['NVIDIA_DRIVER_CAPABILITIES'] == 'compute,video,utility'


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_a_media_worker_names_a_writable_cuda_jit_cache_the_child_inherits(name: str) -> None:
    """ffmpeg runs with no HOME, so the driver's default cache (`~/.nv/ComputeCache`) is not usable;
    both names start with `CUDA_`, a prefix `ffmpeg.child_env` passes on (its own test)."""
    svc_env = env(_services()[name])
    assert svc_env['CUDA_CACHE_PATH'].startswith('/home/appuser/')
    assert int(svc_env['CUDA_CACHE_MAXSIZE']) >= 1 << 30


@pytest.mark.parametrize('name', sorted(WORKERS))
def test_the_pool_healthcheck_names_the_workers_queue(name: str) -> None:
    test = _services()[name]['healthcheck']['test']
    assert test[-2].endswith('celery_pool_healthcheck.py')
    assert test[-1] == WORKERS[name]


RENDER = 'library-render'


def test_the_render_worker_is_the_only_consumer_of_its_queue_in_its_own_profile() -> None:
    svc = _services()[RENDER]
    queue = TaskQueues.MEDIA_RENDER
    assert _consumers(_services(), queue) == [RENDER]
    assert _consumers(_load_yaml(HARNESS)['services'], queue) == [RENDER]
    assert svc['profiles'] == ['render']
    assert QUEUE_PROFILE[queue] == 'render'
    assert _queues(svc) == {queue}
    assert f'--hostname {queue}@%h' in _command(svc)
    assert ' -c 1 ' in _command(svc), 'one render at a time on the one card'
    assert svc['healthcheck']['test'][-1] == queue


def test_the_render_worker_has_its_own_image_the_media_card_and_a_read_only_store() -> None:
    svc = _services()[RENDER]
    assert svc['image'].startswith('${OP_LIBRARY_RENDER_IMAGE:-')
    assert '/openprocessor-library-render:' in svc['image']
    build = _load_yaml(DEV)['services'][RENDER]['build']
    assert (build['dockerfile'], build['target']) == ('Dockerfile', 'render')
    assert 'env_file' not in svc
    found = mounts(svc)
    assert found['/data/store']['read_only'], 'the engine writes the crops; the render never does'
    # the state volume is its own; /app/data is the projects root it shares with the API (the
    # track it reads, the beats file and the mp4 it writes)
    writable = {t for t, m in found.items() if not m['read_only']}
    assert writable == {'/var/lib/openprocessor', '/app/data'}
    devices = svc['deploy']['resources']['reservations']['devices']
    assert devices[0]['device_ids'] == ['${MEDIA_GPU_ID:-0}']
    assert env(svc)['NVIDIA_DRIVER_CAPABILITIES'] == 'compute,video,utility'
    assert env(svc)['OP_PHOTO_PATH_URL'] == 'http://api:8001'


def test_the_harness_runs_both_workers_on_the_harness_image_with_no_gpu() -> None:
    services = _load_yaml(HARNESS)['services']
    for name, queue in WORKERS.items():
        assert 'deploy' not in services[name]
        assert services[name]['healthcheck']['test'][-1] == queue


ANALYSE = 'media-analyse-worker'


def test_the_analysis_worker_receives_every_setting_of_the_worker_that_runs_the_ingest_process_call() -> (
    None
):
    """The analysis job calls the photo engine like ingest does, so it needs the same storage, database,
    queue, encoder and Triton settings: the jobs worker is the one the ingest kinds route to."""
    from src.config.job_kinds import KINDS

    ingest_queue = KINDS['bulk_ingest_run'].queue
    ingest = next(n for n in _consumers(_services(), ingest_queue))
    services = _services()

    def names(service: dict[str, Any]) -> set[str]:
        return set(env(service))

    # what only the jobs worker's own work needs: the API loopback of the bulk run, the training-card map and the arbiter
    own = {
        'OP_API_LOOPBACK_URL',
        'OP_TRAIN_GPU_ORDER',
        'OP_GPU_ARBITER_CONTAINERS',
        'OP_DB_VECTOR_PASSWORD_FILE',
    }
    missing = names(services[ingest]) - own - names(services[ANALYSE])
    assert missing == set()
    assert 'env_file' in services[ANALYSE]
    assert {'OP_CORE_ENCODER', 'OP_STORAGE_URL', 'OP_DB_HOST', 'OP_FRAME_ENGINE_URL'} <= names(
        services[ANALYSE]
    )


def test_the_analysis_worker_has_no_gpu_no_profile_and_the_store_read_write() -> None:
    service = _services()[ANALYSE]
    assert 'profiles' not in service
    assert 'devices' not in str(service.get('deploy', {}))
    assert _queues(service) == {TaskQueues.MEDIA_ANALYSE}
    assert QUEUE_PROFILE[TaskQueues.MEDIA_ANALYSE] == 'core'
    assert mounts(service)['/data/store']['read_only'] is False

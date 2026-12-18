"""The live harness can run the real frame engine, and the pieces a real engine needs are in files, not in a
private overlay (gate op-gate34, harness findings). Offline: the compose files are read, nothing starts."""

from __future__ import annotations

from typing import Any

import pytest

from tests.compose._helpers import REPO_ROOT, _load_yaml


HARNESS = REPO_ROOT / 'docker' / 'test'
SECONDARY = 'OP_INGEST_SECONDARY_DETECTOR_MODEL'


def _services(name: str) -> dict[str, dict[str, Any]]:
    return _load_yaml(HARNESS / name)['services']


def _env(service: dict[str, Any]) -> dict[str, Any]:
    env = service.get('environment') or {}
    if isinstance(env, list):
        return dict(e.split('=', 1) for e in env)
    return env


def test_the_stub_stack_names_the_seeded_classifier_and_every_carrier_is_cleared_by_the_real_engine() -> (
    None
):
    """``seeded_classifier`` exists only in the stub engine's repository: the real engine answers every ingest 503 ``engine_unavailable``."""
    carriers = {n for n, s in _services('compose.yml').items() if SECONDARY in _env(s)}
    assert {'api', 'jobs-worker', 'detection-worker'} <= carriers
    assert {_env(s)[SECONDARY] for n, s in _services('compose.yml').items() if n in carriers} == {
        'seeded_classifier'
    }
    cleared = {n for n, s in _services('compose.real-engine.yml').items() if SECONDARY in _env(s)}
    assert cleared == carriers
    assert {
        _env(s)[SECONDARY]
        for s in _services('compose.real-engine.yml').values()
        if SECONDARY in _env(s)
    } == {''}


def test_no_other_overlay_sets_the_seeded_classifier() -> None:
    others = [p for p in HARNESS.glob('compose.*.yml') if p.name != 'compose.yml']
    for path in others:
        for name, service in _services(path.name).items():
            value = _env(service).get(SECONDARY)
            assert value in (None, ''), f'{path.name} {name}'


def test_the_real_engine_overlay_runs_the_gpu_pipeline_on_one_gpu() -> None:
    engine = _services('compose.real-engine.yml')['frame-engine']
    assert engine['command'] == ['--pipeline', 'gpu']
    assert engine['volumes'] == ['${OP_TEST_MODELS:?set OP_TEST_MODELS}:/models:ro']
    (device,) = engine['deploy']['resources']['reservations']['devices']
    assert device['driver'] == 'nvidia'
    assert device['device_ids'] == ['${OP_TEST_GPU_ID:-0}']


def test_the_real_engine_preloads_the_models_the_ingest_and_analysis_rows_call() -> None:
    value = _env(_services('compose.real-engine.yml')['frame-engine'])['OP_FRAME_ENGINE_PRELOAD']
    # the install's list for the card when the round sets one (scripts/test/lib/card_residency.sh), else this default
    assert value.startswith('${OP_MODEL_PRELOAD:-')
    assert value.endswith('}')
    preload = value.removeprefix('${OP_MODEL_PRELOAD:-').removesuffix('}').split(',')
    assert {
        'yolov11_small_trt_end2end',
        'scrfd_10g_bnkps',
        'arcface_w600k_r50',
        'pe_image_encoder',
    } <= set(preload)
    api = _env(_services('compose.yml')['api'])
    assert api['OP_INGEST_PRIMARY_DETECTOR_MODEL'] in preload


@pytest.mark.parametrize(
    ('overlay', 'names'),
    [
        ('compose.edge.yml', ['probe-client']),
        ('compose.gateway-upstreams.yml', ['grafana', 'prometheus', 'curation-mlflow']),
    ],
)
def test_a_stand_in_on_the_api_image_does_not_inherit_the_api_healthcheck(
    overlay: str, names: list[str]
) -> None:
    """The API image's HEALTHCHECK probes the API port; a container that serves nothing there is never healthy and
    ``up --wait`` fails (https://docs.docker.com/reference/compose-file/services/#healthcheck, ``disable: true``)."""
    services = _services(overlay)
    for name in names:
        assert services[name]['healthcheck'] == {'disable': True}, name


def test_the_harness_gives_the_install_owner_an_email_after_the_migrations() -> None:
    service = _services('compose.yml')['harness-owner-email']
    assert service['depends_on']['db-migrate']['condition'] == 'service_completed_successfully'
    script = ' '.join(service['command'])
    assert 'WHERE is_owner AND email IS NULL' in script
    assert _env(service)['OWNER_EMAIL'] == '${OP_TEST_OWNER_EMAIL:-owner@harness.test}'
    assert '@' in _env(service)['OWNER_EMAIL'].rsplit(':-', 1)[1]


def test_the_media_gpu_overlay_gives_the_transcode_worker_a_card_with_its_video_engines() -> None:
    """The burn-in runs NVDEC and NVENC in media-transcode-worker; the base harness gives it no card (RR5 audit C6).
    The overlay gives it the stack's card and the `video` capability, as docker-compose.yml does for MEDIA_GPU_ID."""
    worker = _services('compose.media-gpu.yml')['media-transcode-worker']
    assert set(_services('compose.media-gpu.yml')) == {'media-transcode-worker'}
    assert _env(worker)['NVIDIA_DRIVER_CAPABILITIES'] == 'compute,video,utility'
    (device,) = worker['deploy']['resources']['reservations']['devices']
    assert device == {
        'driver': 'nvidia',
        'device_ids': ['${OP_TEST_GPU_ID:-0}'],
        'capabilities': ['gpu'],
    }
    assert 'deploy' not in _services('compose.yml')['media-transcode-worker']


def test_the_base_harness_has_a_fake_segmenter_and_every_reader_of_its_url_points_at_it() -> None:
    """The harness region profile has no detector, so the product refuses it (422 ``no_candidate_source``)
    unless ``OP_SEGMENTER_URL`` is set; the stand-in lives in the base file, not in one overlay."""
    services = _services('compose.yml')
    assert 'fake-segmenter' in services
    assert 'build' in services['fake-segmenter']
    assert services['api']['depends_on']['fake-segmenter']['condition'] == 'service_healthy'
    readers = {n for n, s in services.items() if 'OP_SEGMENTER_URL' in _env(s)}
    assert {'api', 'jobs-worker', 'detection-worker'} <= readers
    assert {_env(services[n])['OP_SEGMENTER_URL'] for n in readers} == {
        'http://fake-segmenter:8000'
    }
    assert 'fake-segmenter' not in _services('compose.docs-shots.yml')

"""Triton is gone: the native frame engine mounts the model repository and serves the models itself.

The guard keeps every Triton server path (the service, its image, its Dockerfile, its network, its
settings and ports) out of the tracked tree. Records may name them: ``CHANGELOG.md``, the plans under
``docs/design/``, the research and review notes, the measurement and release records of past versions
(``docs/benchmarks/``, ``docs/releases/``, ``docs/PERFORMANCE.md``), the third-party credits in
``ATTRIBUTION.md``, the parity ledgers, and the generated test-duration table. The retired lists and the
tests that pin the refusal may spell the retired names, because they must.

``_OWED`` lists the paths another lane still owns that name Triton, each with the owner; the list only
shrinks. A path of the lane that wrote this guard is never listed here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from compose._helpers import _load_yaml


ROOT = Path(__file__).resolve().parents[1]

_RECORDS = (
    'CHANGELOG.md',
    'ATTRIBUTION.md',
    'docs/design/',
    'docs/benchmarks/',
    'docs/releases/',
    'docs/research/',
    'docs/reviews/',
    'docs/PERFORMANCE.md',
    'tests/parity/ledger/',
    '.test_durations',
)

#: Where a retired name is spelled on purpose: the retired lists, and the tests that pin them.
_RETIRED_HOMES = (
    'src/config/retired_env.py',
    'scripts/lib/retired_env.sh',
    'scripts/codegen/retired_env_contract.py',
    'contracts/json/retired_env.json',
    'tests/test_no_triton.py',
    'tests/test_env_surface.py',
    'tests/config/test_retired_env.py',
    'tests/config/test_retired_env_model_names.py',
    'tests/compose/test_engine_callers_env.py',
    'tests/installer/test_env_upgrade.py',
)

_PY_CUTOVER = (
    'the Triton-final lane (after v8-py-cutover): the Triton client, router, promote path,'
    ' harness stand-in and their tests'
)
_RUST_REMOVAL = 'rust removal after tensor-dyn: the engine settings and the N0 bed still speak the Triton protocol'
_EXPORT_LANE = 'a later export lane: the TensorRT builders of export/'
_HELM = 'the Helm chart rework: its GPU pod still runs Triton (templates/triton.yaml)'

_PY_CUTOVER_PATHS = (
    'src/services/models/server_status.py',
    'tests/clients/test_promote_on_engine.py',
    'docker/test/README.md',
    'docker/test/compose.built.yml',
    'docker/test/compose.real-engine.yml',
    'docker/test/compose.yml',
    'docker/test/fake_consumers.py',
    'docker/test/fake_triton.py',
    'docker/trainer/incumbent_compare.py',
    'export/promote_tasks.py',
    'export/promote_tasks.py',
    'frontend/e2e/stubbed/test_models_page.py',
    'frontend/e2e/stubbed/test_models_sharing.py',
    'pyproject.toml',
    'scripts/codegen/vulture_whitelist.py',
    'src/clients/triton_client.py',
    'src/clients/triton_client_manager.py',
    'src/clients/triton_pool_core.py',
    'src/clients/triton_router.py',
    'src/domain/fused_detector_config.py',
    'src/routers/curation/models.py',
    'src/services/training/triton_http.py',
    'src/services/training/triton_promote.py',
    'src/services/training/triton_reload.py',
    'src/services/training/triton_repo.py',
    'src/services/training/yolo_triton_config.py',
    'tests/clients/_video_engine_fake.py',
    'tests/clients/test_text_tower_on_engine.py',
    'tests/clients/test_triton_router.py',
    'tests/compose/test_fake_triton_core_models.py',
    'tests/compose/test_fake_triton_http.py',
    'tests/compose/test_harness_real_engine_overlay.py',
    'tests/compose/test_harness_secret_parity.py',
    'tests/curation/test_no_profile_gating.py',
    'tests/curation/test_promoted_model_unload_marker.py',
    'tests/curation/test_router_wireup.py',
    'tests/curation/test_yolo26_triton_config.py',
    'tests/curation/triton_promote/_helpers.py',
    'tests/curation/triton_promote/test_promote_engine_build.py',
    'tests/curation/triton_promote/test_repo_resolution_and_reload_promoted.py',
    'tests/gpu/test_gpu_crop_encoder.py',
    'tests/gpu/test_gpu_decode_parity.py',
    'tests/gpu/test_gpu_faces.py',
    'tests/integration/ingest_fakes.py',
    'tests/integration/test_ingest_roundtrip.py',
    'tests/library/test_calendar_ics_accounts.py',
    'tests/library/test_calendar_ics_fetch.py',
    'tests/live/_ingest_support.py',
    'tests/live/test_live_ingest.py',
    'tests/live/test_live_train_promote.py',
    'tests/periodic/test_gpu_arbiter_tick.py',
    'tests/periodic/test_reload_promoted_tick.py',
    'tests/periodic/test_serving_inventory_servers.py',
    'tests/projects/test_promote_namespacing.py',
    'tests/promote/test_promote_on_export_worker.py',
    'tests/research_scripts/test_question_model.py',
    'tests/services/test_serving_router.py',
    'tests/tasks/test_beat_schedule_arbiter_conditional.py',
    'tests/tasks/test_celery_config.py',
    'tests/test_full_system.py',
)

_RUST_REMOVAL_PATHS = (
    'docker/frame-engine/compose.n0.yml',
    'engine/crates/frame_engine/src/settings.rs',
    'engine/crates/frame_engine/src/stub_picture.rs',
    'engine/crates/frame_engine/tests/golden/settings_cases.json',
    'engine/crates/gpu_frame/src/model_server.rs',
    'engine/crates/op_engine_client/src/settings.rs',
    'tests/compose/test_n0_bed.py',
)

_EXPORT_LANE_PATHS = (
    'export/export_face_recognition.py',
    'export/export_paddleocr_det.py',
    'export/export_paddleocr_rec.py',
    'export/export_scrfd.py',
    'tests/test_export_paddleocr_rec.py',
)

#: Path -> the lane that owns it and removes the Triton reference. Shrinks to nothing.
_OWED: dict[str, str] = {
    **dict.fromkeys(_PY_CUTOVER_PATHS, _PY_CUTOVER),
    **dict.fromkeys(_RUST_REMOVAL_PATHS, _RUST_REMOVAL),
    **dict.fromkeys(_EXPORT_LANE_PATHS, _EXPORT_LANE),
    'deploy/helm/openprocessor/values.yaml': _HELM,
}

_SERVER_PATH = (
    r'triton-server|tritonserver|Dockerfile\.triton|docker/triton|openprocessor-triton|triton_net'
    r'|triton-sdk|fake[-_]triton|\bOP_TRITON_|OP_HOME_TRITON|OP_TEST_TRITON'
    r'|TRITON_(GPU_ID|HTTP_PORT|GRPC_PORT|METRICS_PORT|HTTP_URL)'
)


def _git_grep(pattern: str, *, allowed: tuple[str, ...]) -> list[str]:
    exclude = [f':(exclude){p}' for p in allowed]
    done = subprocess.run(
        ['git', 'grep', '-n', '-I', '-i', '-E', '-e', pattern, '--', '.', *exclude],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    return done.stdout.splitlines()


def test_the_triton_image_files_are_not_tracked() -> None:
    done = subprocess.run(
        ['git', 'ls-files', '--', 'Dockerfile.triton', 'docker/triton'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.split() == []


def test_nothing_names_a_triton_server_path() -> None:
    hits = _git_grep(_SERVER_PATH, allowed=(*_RECORDS, *_RETIRED_HOMES, *_OWED))
    assert hits == [], 'a Triton server path outside the records:\n' + '\n'.join(hits)


@pytest.mark.parametrize('path', sorted(_OWED))
def test_an_owed_path_still_names_triton(path: str) -> None:
    """An entry that no longer names Triton is deleted from ``_OWED``, so the list shrinks."""
    hits = _git_grep(_SERVER_PATH, allowed=())
    assert any(h.startswith(f'{path}:') for h in hits), (
        f'{path} is clean: remove it from _OWED ({_OWED[path]})'
    )


def test_no_compose_file_of_the_product_has_a_triton_service_image_network_or_volume() -> None:
    """The names the stack is made of. The client setting ``TRITON_URL`` (and the front-end's
    ``PUBLIC_TRITON_API_URL``) is a variable name the Python code still reads: lane v8-py-cutover renames it."""
    files = subprocess.run(
        ['git', 'ls-files', 'docker-compose*.yml'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.split()
    assert files
    found: list[str] = []
    for name in files:
        compose = _load_yaml(ROOT / name)
        services = compose.get('services') or {}
        names = [
            *services,
            *(compose.get('networks') or {}),
            *(compose.get('volumes') or {}),
            *(str(spec.get('image', '')) for spec in services.values()),
            *(str(spec.get('container_name', '')) for spec in services.values()),
            *(dep for spec in services.values() for dep in (spec.get('depends_on') or {})),
        ]
        found += [f'{name}: {n}' for n in names if 'triton' in n.lower()]
    assert found == []

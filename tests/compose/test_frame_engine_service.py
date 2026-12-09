"""The frame-engine service: the shape its CUDA shared-memory transport and its recovery need."""

from __future__ import annotations

from compose._helpers import REPO_ROOT, _load_yaml, _services


def _engine() -> dict:
    return _services()['frame-engine']


def test_the_engine_is_in_the_core_stack_and_comes_back_by_itself() -> None:
    engine = _engine()
    assert 'profiles' not in engine
    assert engine['restart'] == 'always'


def test_the_engine_runs_under_an_init_so_it_reaps_what_it_spawns() -> None:
    assert _engine()['init'] is True


def test_there_is_no_model_server_service_in_any_compose_file() -> None:
    """v0.8.0: the engine serves the models itself; no compose file has a Triton service or volume."""
    for path in sorted(REPO_ROOT.glob('docker-compose*.yml')):
        services = (_load_yaml(path).get('services') or {}).keys()
        assert not [n for n in services if 'triton' in n], (path.name, services)


def test_the_engine_mounts_the_model_repository_read_only_and_serves_every_family() -> None:
    engine = _engine()
    assert './models:/models:ro' in engine['volumes']
    env = {e.split('=', 1)[0]: e.split('=', 1)[1] for e in engine['environment']}
    assert env['OP_FRAME_ENGINE_MODEL_DIR'] == '/models'
    assert env['OP_FRAME_ENGINE_NATIVE_FAMILIES'] == (
        '${OP_FRAME_ENGINE_NATIVE_FAMILIES:-yolo,pe,clip,plate,faces,ocr}'
    )
    assert env['OP_FRAME_ENGINE_PRELOAD'].startswith('${OP_MODEL_PRELOAD:-')


def test_the_engine_reads_no_model_server_setting() -> None:
    env = {e.split('=', 1)[0] for e in _engine()['environment']}
    assert not {n for n in env if 'TRITON' in n or n == 'OP_FRAME_ENGINE_TRANSPORT'}


def test_the_engine_has_the_card_the_installer_names() -> None:
    devices = _engine()['deploy']['resources']['reservations']['devices']
    assert devices[0]['device_ids'] == ['${FRAME_ENGINE_GPU_ID:-0}']


def test_the_engine_checks_readiness_and_waits_for_no_model_server() -> None:
    engine = _engine()
    assert not [d for d in engine['depends_on'] if 'triton' in d]
    probe = ' '.join(str(a) for a in engine['healthcheck']['test'])
    assert 'op-frame-engine health' in probe
    env = {e.split('=', 1)[0]: e.split('=', 1)[1] for e in engine['environment']}
    assert env['OP_FRAME_ENGINE_CROP_MAX_SIDE'] == '${OP_CROP_MAX_SIDE:-0}'


def test_the_dev_overlay_builds_the_engine_from_the_repo_root() -> None:
    dev = _load_yaml(REPO_ROOT / 'docker-compose.dev.yml')['services']['frame-engine']
    assert dev['build'] == {
        'context': '.',
        'dockerfile': 'docker/frame-engine/Dockerfile',
        # the wire contract the engine embeds comes from a named build context
        'additional_contexts': {'contracts_json': './contracts/json'},
        # CARGO_CACHE_SCOPE keys the cargo target cache per build line (see the Dockerfile)
        'args': {
            'OP_BUILD_SHA': '${OP_BUILD_SHA:-}',
            'CARGO_CACHE_SCOPE': '${CARGO_CACHE_SCOPE:-default}',
        },
    }


def test_every_size_the_installer_writes_reaches_the_engine() -> None:
    """The installer writes sizes into .env (``scripts/lib/config.sh``); the service passes each one the
    engine still reads. The engine reads an empty lane count as unset (``settings.rs`` ``Env::raw``),
    so the lanes keep their derived default (the cores, lowered to what fits on the card)."""
    env = {e.split('=', 1)[0]: e.split('=', 1)[1] for e in _engine()['environment']}
    assert {
        name: env.get(name)
        for name in (
            'OP_FRAME_ENGINE_POOL_MIB',
            'OP_FRAME_ENGINE_BUDGET_MIB',
            'OP_FRAME_ENGINE_LANES',
            'OP_FRAME_ENGINE_WORKERS',
        )
    } == {
        'OP_FRAME_ENGINE_POOL_MIB': '${OP_FRAME_ENGINE_POOL_MIB:-4096}',
        'OP_FRAME_ENGINE_BUDGET_MIB': '${OP_FRAME_ENGINE_BUDGET_MIB:-2048}',
        'OP_FRAME_ENGINE_LANES': '${OP_FRAME_ENGINE_LANES:-}',
        'OP_FRAME_ENGINE_WORKERS': '${OP_FRAME_ENGINE_WORKERS:-16}',
    }

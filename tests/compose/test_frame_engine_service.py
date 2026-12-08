"""The frame-engine service: the shape its CUDA shared-memory transport and its recovery need."""

from __future__ import annotations

import re

from compose._helpers import REPO_ROOT, _load_yaml, _services


_TRITON_START = '/opt/openprocessor/start.sh'


def _engine() -> dict:
    return _services()['frame-engine']


def test_the_engine_is_in_the_core_stack_and_comes_back_by_itself() -> None:
    engine = _engine()
    assert 'profiles' not in engine
    assert engine['restart'] == 'always'


def test_the_engine_runs_under_an_init_so_it_is_never_process_one() -> None:
    """Registering a CUDA shared-memory region fails when the registering process has the model
    server's process id; both are 1 without an init (spike E0, results/ns_tests.jsonl)."""
    assert _engine()['init'] is True


def test_triton_and_the_engine_never_share_a_process_id() -> None:
    """Triton refuses a CUDA IPC handle exported by a process with its own process id ("failed to
    open CUDA IPC handle: invalid device context"; spike E0, plan 13). The engine runs under an
    init, so it is never PID 1; Triton must be PID 1 too, not another init child. With an init
    on both, each lands on the same number (57 in the op-c6-min gate run) and the engine never
    registers its region. The command is the start script, which ends in `exec tritonserver`, so
    tritonserver replaces the shell and is PID 1."""
    triton = _services()['triton-server']
    assert triton.get('init') is not True
    assert _engine()['init'] is True
    assert triton['command'][0] == _TRITON_START
    last_command = [
        ln.strip()
        for ln in (REPO_ROOT / 'docker/triton/start.sh').read_text().splitlines()
        if ln.strip() and not ln.strip().startswith('#')
    ][-1]
    assert last_command.startswith('exec tritonserver ')
    dockerfile = (REPO_ROOT / 'Dockerfile.triton').read_text()
    assert f'docker/triton/start.sh {_TRITON_START}' in dockerfile
    assert not re.search(r'^\s*ENTRYPOINT\b', dockerfile, re.MULTILINE)
    for overlay in sorted(REPO_ROOT.glob('docker-compose.*.yml')):
        override = (_load_yaml(overlay).get('services') or {}).get('triton-server') or {}
        assert override.get('init') is not True, overlay.name
        if 'command' in override:
            assert override['command'][0] == _TRITON_START, overlay.name


def test_no_triton_model_uses_the_python_backend() -> None:
    """Triton runs without an init (see above), so it must never fork backend stub processes
    that would need reaping."""
    python_backed = [
        str(path.relative_to(REPO_ROOT))
        for path in sorted((REPO_ROOT / 'models').glob('*/config.pbtxt'))
        if re.search(r'^\s*(backend|platform)\s*:\s*"python"', path.read_text(), re.MULTILINE)
    ]
    assert not python_backed, python_backed


def test_the_engine_shares_tritons_card_unless_told_otherwise() -> None:
    devices = _engine()['deploy']['resources']['reservations']['devices']
    assert devices[0]['device_ids'] == ['${FRAME_ENGINE_GPU_ID:-${TRITON_GPU_ID:-0}}']


def test_triton_accepts_client_shared_memory() -> None:
    command = [str(a) for a in _services()['triton-server']['command']]
    assert '--allow-client-shm=true' in command


def test_the_engine_starts_after_triton_and_checks_readiness() -> None:
    engine = _engine()
    assert 'triton-server' in engine['depends_on']
    probe = ' '.join(str(a) for a in engine['healthcheck']['test'])
    assert 'op-frame-engine health' in probe
    env = {e.split('=', 1)[0]: e.split('=', 1)[1] for e in engine['environment']}
    assert env['OP_FRAME_ENGINE_TRITON_URL'] == '${OP_FRAME_ENGINE_TRITON_URL:-triton-server:8001}'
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
    """The installer writes five sizes into .env (``scripts/lib/config.sh``); the service passes
    each one. The engine reads an empty lane count as unset (``settings.rs`` ``Env::raw``), so
    the lanes keep their derived default (the cores, lowered to what fits on the card)."""
    env = {e.split('=', 1)[0]: e.split('=', 1)[1] for e in _engine()['environment']}
    assert {
        name: env.get(name)
        for name in (
            'OP_FRAME_ENGINE_REGION_MIB',
            'OP_FRAME_ENGINE_POOL_MIB',
            'OP_FRAME_ENGINE_BUDGET_MIB',
            'OP_FRAME_ENGINE_LANES',
            'OP_FRAME_ENGINE_WORKERS',
        )
    } == {
        'OP_FRAME_ENGINE_REGION_MIB': '${OP_FRAME_ENGINE_REGION_MIB:-1024}',
        'OP_FRAME_ENGINE_POOL_MIB': '${OP_FRAME_ENGINE_POOL_MIB:-4096}',
        'OP_FRAME_ENGINE_BUDGET_MIB': '${OP_FRAME_ENGINE_BUDGET_MIB:-2048}',
        'OP_FRAME_ENGINE_LANES': '${OP_FRAME_ENGINE_LANES:-}',
        'OP_FRAME_ENGINE_WORKERS': '${OP_FRAME_ENGINE_WORKERS:-16}',
    }

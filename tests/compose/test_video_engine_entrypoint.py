"""The video engine's entrypoint: the start-up checks and the flags it hands the binary.

The script runs on the host against stand-ins for `nvidia-smi`, `dpkg-query`, `gst-inspect-1.0` and the
binary, so every check is exercised without a GPU or a container. Docs for the GStreamer registry rule:
https://gstreamer.freedesktop.org/documentation/gstreamer/gstregistry.html
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from compose._helpers import REPO_ROOT


ENTRYPOINT = REPO_ROOT / 'docker' / 'video-engine' / 'entrypoint.sh'

_NVIDIA_SMI = """#!/usr/bin/env bash
case "$*" in
  -L) for i in $(seq 1 "${FAKE_GPUS:-1}"); do echo "GPU $((i-1)): ${FAKE_GPU_NAME:-NVIDIA RTX A6000} (UUID: GPU-$i)"; done ;;
  *name*) echo "${FAKE_GPU_NAME:-NVIDIA RTX A6000}" ;;
  *compute_cap*) echo "8.6" ;;
esac
"""
_DPKG_QUERY = '#!/usr/bin/env bash\necho "10.16.0.72-1+cuda13.2"\n'
_GST_INSPECT = '#!/usr/bin/env bash\n[[ "$1" != "${FAKE_MISSING_ELEMENT:-}" ]]\n'
_ENGINE = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_CALLS"
[[ "$1" != "--build-engines" || -z "${FAKE_BUILD_FAILS:-}" ]]
"""


@dataclass
class Run:
    code: int
    stderr: str
    calls: list[str]
    registry: Path


def _stub(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(body)
    path.chmod(0o755)


def _run(tmp_path: Path, args: list[str], **env: str) -> Run:
    bin_dir = tmp_path / 'stubs'
    home = tmp_path / 'home'
    models = tmp_path / 'models'
    for directory in (bin_dir, home / 'bin', models, tmp_path / 'reg'):
        directory.mkdir(parents=True, exist_ok=True)
    _stub(bin_dir, 'nvidia-smi', _NVIDIA_SMI)
    _stub(bin_dir, 'dpkg-query', _DPKG_QUERY)
    _stub(bin_dir, 'gst-inspect-1.0', _GST_INSPECT)
    _stub(home / 'bin', 'video_engine', _ENGINE)
    manifest = models / 'manifest.json'
    if 'NO_MANIFEST' not in env:
        manifest.write_text(env.pop('MANIFEST', '{"schema": "op-video-models-1"}'))
    registry = tmp_path / 'reg' / 'gst-registry.bin'
    registry.write_bytes(b'poisoned')
    calls = tmp_path / 'calls.txt'
    calls.write_text('')
    full = {
        'PATH': f'{bin_dir}:/usr/bin:/bin',
        'VE_HOME': str(home),
        'VE_MODELS_DIR': str(models),
        'VE_ENGINES_ROOT': str(tmp_path / 'engines'),
        'VE_MEDIA_ROOTS': '/data/store:/data/source:/var/lib/openprocessor',
        'VE_GRPC_PORT': '50051',
        'VE_METRICS_PORT': '8002',
        'VE_DRAIN_SECONDS': '30',
        'VE_IDLE_SECONDS': '600',
        'GST_REGISTRY': str(registry),
        'CUDA_VERSION': '13.2.0.046',
        'FAKE_CALLS': str(calls),
        **{k: v for k, v in env.items() if k != 'NO_MANIFEST'},
    }
    done = subprocess.run(
        ['/bin/bash', str(ENTRYPOINT), *args],
        env=full,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return Run(done.returncode, done.stderr, calls.read_text().splitlines(), registry)


def _flag(call: str, name: str) -> str:
    return next(a.split('=', 1)[1] for a in call.split() if a.startswith(f'{name}='))


def test_serve_builds_then_serves_with_the_flags_from_the_environment(tmp_path: Path) -> None:
    run = _run(
        tmp_path,
        ['serve'],
        OP_VIDEO_ENGINE_SLOTS='8',
        OP_VIDEO_ENGINE_FRESH_SLOTS='1',
        OP_VIDEO_DETECTOR_PRECISION='int8',
    )
    assert run.code == 0, run.stderr
    build, serve = run.calls
    assert build.startswith('--build-engines ')
    assert _flag(build, '--engine-dir') == _flag(serve, '--engine-dir')
    assert 'build-engines' not in serve
    assert _flag(serve, '--slots') == '8'
    assert _flag(serve, '--fresh-slots') == '1'
    assert _flag(serve, '--detector-precision') == 'int8'
    assert _flag(serve, '--listen') == '0.0.0.0:50051'
    assert _flag(serve, '--metrics-listen') == '0.0.0.0:8002'
    assert _flag(serve, '--drain-seconds') == '30'
    assert _flag(serve, '--idle-timeout-seconds') == '600'
    roots = [a for a in serve.split() if a.startswith('--media-root=')]
    assert roots == [
        '--media-root=/data/store',
        '--media-root=/data/source',
        '--media-root=/var/lib/openprocessor',
    ]


def test_the_defaults_are_16_slots_2_fresh_and_fp16(tmp_path: Path) -> None:
    run = _run(tmp_path, [])
    assert run.code == 0, run.stderr
    serve = run.calls[-1]
    assert (_flag(serve, '--slots'), _flag(serve, '--fresh-slots')) == ('16', '2')
    assert _flag(serve, '--detector-precision') == 'fp16'


def test_a_registry_left_in_the_image_is_removed_before_the_check(tmp_path: Path) -> None:
    run = _run(tmp_path, ['serve'])
    assert not run.registry.exists()


def test_the_engine_key_names_what_binds_a_plan(tmp_path: Path) -> None:
    key = Path(_flag(_run(tmp_path / 'a', []).calls[-1], '--engine-dir')).name
    assert key.startswith('trt10.16.0.72-cuda13.2-sm86-nvidia-rtx-a6000-b16-fp16-m')
    others = {
        'slots': _run(tmp_path / 'b', [], OP_VIDEO_ENGINE_SLOTS='8'),
        'precision': _run(tmp_path / 'c', [], OP_VIDEO_DETECTOR_PRECISION='int8'),
        'card': _run(tmp_path / 'd', [], FAKE_GPU_NAME='NVIDIA GeForce RTX 3080 Ti'),
        'models': _run(tmp_path / 'e', [], MANIFEST='{"schema": "other"}'),
    }
    keys = {n: Path(_flag(r.calls[-1], '--engine-dir')).name for n, r in others.items()}
    assert all(k != key for k in keys.values()), keys
    assert len(set(keys.values())) == 4, keys


def test_two_visible_cards_refuse_the_start(tmp_path: Path) -> None:
    run = _run(tmp_path, [], FAKE_GPUS='2')
    assert run.code == 1
    assert '2 GPUs visible' in run.stderr
    assert run.calls == []


def test_a_missing_manifest_refuses_the_start(tmp_path: Path) -> None:
    run = _run(tmp_path, [], NO_MANIFEST='1')
    assert run.code == 1
    assert 'manifest missing' in run.stderr
    assert run.calls == []


def test_an_element_that_does_not_load_refuses_the_start_and_is_named(tmp_path: Path) -> None:
    run = _run(tmp_path, [], FAKE_MISSING_ELEMENT='nvtracker')
    assert run.code == 1
    assert 'nvtracker' in run.stderr
    assert run.calls == []


@pytest.mark.parametrize(
    'env',
    [
        {'OP_VIDEO_ENGINE_SLOTS': '0'},
        {'OP_VIDEO_ENGINE_SLOTS': 'many'},
        {'OP_VIDEO_ENGINE_SLOTS': '4', 'OP_VIDEO_ENGINE_FRESH_SLOTS': '5'},
        {'OP_VIDEO_DETECTOR_PRECISION': 'fp32'},
    ],
)
def test_a_bad_setting_is_refused_by_name(tmp_path: Path, env: dict[str, str]) -> None:
    run = _run(tmp_path, [], **env)
    assert run.code == 1
    assert 'OP_VIDEO_' in run.stderr
    assert run.calls == []


def test_a_failed_engine_build_still_serves_so_status_can_say_which(tmp_path: Path) -> None:
    run = _run(tmp_path, ['serve'], FAKE_BUILD_FAILS='1')
    assert run.code == 0
    assert len(run.calls) == 2
    assert 'serving as not ready' in run.stderr


def test_build_engines_mode_builds_and_stops(tmp_path: Path) -> None:
    run = _run(tmp_path, ['build-engines'])
    assert run.code == 0
    assert len(run.calls) == 1
    assert run.calls[0].startswith('--build-engines ')


def test_build_engines_mode_fails_when_the_build_does(tmp_path: Path) -> None:
    run = _run(tmp_path, ['build-engines'], FAKE_BUILD_FAILS='1')
    assert run.code == 1


def test_another_command_is_run_as_given(tmp_path: Path) -> None:
    done = subprocess.run(
        ['/bin/bash', str(ENTRYPOINT), 'echo', 'hello'],
        env={'PATH': os.environ['PATH']},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.stdout.strip() == 'hello'

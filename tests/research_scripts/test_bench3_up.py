"""up.sh: the default project is refused, every compose call carries the opbench project, bounded waits, no secrets."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


UP = Path(__file__).resolve().parents[2] / 'docker' / 'bench' / 'three_stacks' / 'up.sh'
CONFIG = UP.parent / 'config.env'


def _run(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    full = {**os.environ, 'PY': sys.executable, **(env or {})}
    return subprocess.run(
        ['bash', str(UP), *args], capture_output=True, text=True, timeout=60, env=full, check=False
    )


def test_the_default_project_name_is_refused() -> None:
    done = _run('--dry-run', '--project', 'openprocessor', 'up', 'a')
    assert done.returncode == 2
    assert 'never the default project' in done.stderr
    assert 'docker' not in done.stdout


def test_another_stacks_project_is_refused_too() -> None:
    assert _run('--dry-run', '--project', 'opbench-b', 'up', 'a').returncode == 2


def test_a_project_from_the_environment_is_not_used() -> None:
    done = _run('--dry-run', 'up', 'a', env={'COMPOSE_PROJECT_NAME': 'openprocessor'})
    assert done.returncode == 0
    assert 'env -i ' in done.stdout
    assert 'COMPOSE_PROJECT_NAME' not in done.stdout.replace('opbench', '')
    assert '-p opbench-a' in done.stdout


@pytest.mark.parametrize('stack', ['a', 'b', 'c'])
def test_every_compose_call_names_its_project_and_is_bounded(stack: str) -> None:
    for cmd in ('up', 'down', 'ps', 'check'):
        done = _run('--dry-run', cmd, stack)
        assert done.returncode == 0, done.stderr
        compose_lines = [x for x in done.stdout.splitlines() if 'docker compose' in x]
        assert compose_lines
        for line in compose_lines:
            assert f'-p opbench-{stack}' in line
            assert 'timeout --kill-after=30s' in line


def test_up_waits_with_a_bound_and_never_starts_flower() -> None:
    out = _run('--dry-run', 'up', 'a').stdout
    assert '--wait-timeout 600' in out
    assert 'flower' not in out


def test_stack_b_video_engine_only_with_the_flag() -> None:
    assert 'video-engine-0' not in _run('--dry-run', 'up', 'b').stdout
    video = _run('--dry-run', 'up', 'b', '--video').stdout
    assert 'video-engine-0' in video
    assert '--profile video' in video
    assert _run('--dry-run', 'up', 'c', '--video').returncode == 2


def test_env_file_pins_gpu_zero_loopback_and_local_tags() -> None:
    for stack, port in (('a', 6700), ('b', 6800), ('c', 6900)):
        out = _run('--dry-run', 'env', stack).stdout
        assert 'TRITON_GPU_ID=0' in out
        assert 'FRAME_ENGINE_GPU_ID=0' in out
        assert 'OP_BIND_ADDRESS=127.0.0.1' in out
        assert 'CUDA_DEVICE_ORDER=PCI_BUS_ID' in out
        assert f'API_PORT={port + 3}' in out
        assert f'COMPOSE_PROJECT_NAME=opbench-{stack}' in out
        assert ':latest' not in out
        assert f'opbench-{stack}/' in out


def test_secrets_of_b_and_c_are_throwaway_and_never_the_main_checkouts() -> None:
    for stack in ('b', 'c'):
        out = _run('--dry-run', 'env', stack).stdout
        line = next(x for x in out.splitlines() if 'OP_SECRETS_DIR=' in x)
        assert f'/worktrees/bench-{stack}/.claude/tmp/bench-secrets/secrets' in line


def test_stack_b_is_pulled_by_digest_only(tmp_path: Path) -> None:
    here = tmp_path / 'docker/bench/three_stacks'
    here.mkdir(parents=True)
    shutil.copy(UP, here / 'up.sh')
    (here / 'config.env').write_text(
        '\n'.join(
            line.split('=')[0] + '=' if line.startswith('BENCH_DIGEST_B_TRITON=') else line
            for line in CONFIG.read_text().splitlines()
        )
        + '\n'
    )
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True, timeout=30)
    done = subprocess.run(
        ['bash', str(here / 'up.sh'), 'images', 'b'],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, 'HOME': '/nonexistent'},
        check=False,
    )
    assert done.returncode == 2
    assert 'pulled by digest only' in done.stderr


def test_the_committed_config_pins_every_stack_b_image_by_sha256() -> None:
    text = CONFIG.read_text()
    for name in ('TRITON', 'FRAME_ENGINE', 'API', 'SERVER', 'POSTGRES', 'EXPORT'):
        assert re.search(rf'\nBENCH_DIGEST_B_{name}=sha256:[0-9a-f]{{64}}\n', text), name


def test_the_tags_are_never_latest_and_ports_do_not_collide() -> None:
    text = CONFIG.read_text()
    assert 'latest' not in text
    ports = [int(x.split('=')[1]) for x in text.splitlines() if x.startswith('BENCH_PORT_')]
    assert len(set(ports)) == 3
    assert all(abs(a - b) >= 100 for a in ports for b in ports if a != b)


def test_unknown_command_and_stack_are_refused() -> None:
    assert _run('--dry-run', 'wipe', 'a').returncode == 2
    assert _run('--dry-run', 'up', 'd').returncode == 2


def test_help_prints_the_header() -> None:
    done = _run('--help')
    assert done.returncode == 0
    assert 'Usage: up.sh' in done.stdout


def _compose_lines(stack: str, cmd: str) -> list[str]:
    done = _run('--dry-run', cmd, stack)
    assert done.returncode == 0, done.stderr
    return [x for x in done.stdout.splitlines() if 'docker compose' in x]


@pytest.mark.parametrize('stack', ['a', 'b', 'c'])
def test_every_compose_file_argument_is_absolute_and_in_the_stacks_worktree(stack: str) -> None:
    # Compose opens a relative -f from the process cwd, not --project-directory (Docker Compose CLI reference).
    for cmd in ('up', 'down', 'ps', 'check', 'images'):
        for line in _compose_lines(stack, cmd):
            words = shlex.split(line.removeprefix('RUN:'))
            files = [words[i + 1] for i, w in enumerate(words) if w == '-f']
            assert files, line
            for f in files:
                assert f.startswith('/'), f'relative -f {f} in: {line}'
                assert f'/worktrees/bench-{stack}/' in f


@pytest.mark.parametrize('stack', ['a', 'b', 'c'])
def test_compose_runs_in_a_clean_environment_so_exported_op_variables_cannot_leak(
    stack: str,
) -> None:
    env = {'OP_SECRETS_DIR': '/main/secrets', 'API_PORT': '1', 'TRITON_GPU_ID': '2'}
    done = _run('--dry-run', 'up', stack, env=env)
    line = next(x for x in done.stdout.splitlines() if 'docker compose' in x)
    words = shlex.split(line.removeprefix('RUN:'))
    assert words[words.index('timeout') + 3 :][0:2] == ['env', '-i']
    assert '/main/secrets' not in done.stdout
    assert not any(
        w.startswith(('OP_', 'API_PORT', 'TRITON_GPU_ID')) for w in words[: words.index('docker')]
    )


def test_stack_c_builds_its_postgres_and_export_images() -> None:
    line = next(x for x in _compose_lines('c', 'images') if ' build ' in x)
    assert line.rstrip().endswith('frame-engine api api-py postgres model-export')


@pytest.mark.parametrize('stack', ['a', 'b', 'c'])
def test_the_bed_overlay_is_the_last_compose_file_of_every_run_call(stack: str) -> None:
    for cmd in ('up', 'down', 'ps', 'check'):
        for line in _compose_lines(stack, cmd):
            words = shlex.split(line.removeprefix('RUN:'))
            files = [words[i + 1] for i, w in enumerate(words) if w == '-f']
            assert files[-1].endswith(f'/worktrees/bench-{stack}/.claude/tmp/bench.overlay.yml')


@pytest.mark.parametrize(('stack', 'base'), [('a', 6700), ('b', 6800), ('c', 6900)])
def test_the_overlay_command_renders_with_the_stacks_port_block_and_models(
    stack: str, base: int
) -> None:
    done = _run('--dry-run', 'overlay', stack)
    assert done.returncode == 0, done.stderr
    words = shlex.split(done.stdout.removeprefix('RUN:'))
    assert words[words.index('--stack') + 1] == stack
    assert words[words.index('--base-port') + 1] == str(base)
    assert 'yolov11_small_trt_end2end' in words[words.index('--models') + 1]
    assert words[words.index('--datasets-dir') + 1].endswith('artifacts_local/datasets')
    assert 'env' in words[:2]
    assert '-i' in words[:3]


def test_stack_a_opensearch_port_is_offset_into_its_block() -> None:
    assert 'OPENSEARCH_PORT=6707' in _run('--dry-run', 'env', 'a').stdout


def test_digests_inspects_every_published_repository_and_fills_the_config() -> None:
    done = _run('--dry-run', 'digests')
    assert done.returncode == 0, done.stderr
    for repo in ('triton', 'frame-engine', 'server', 'postgres', 'export'):
        assert f'davidamacey/openprocessor-{repo}:0.7.0' in done.stdout
    assert 'davidamacey/openprocessor:0.7.0' in done.stdout
    assert done.stdout.count('imagetools inspect') == 6
    assert 'BENCH_DIGEST_B_EXPORT' in done.stdout
    assert 'timeout --kill-after=30s' in done.stdout


def test_the_config_has_a_digest_line_for_every_pulled_image() -> None:
    text = CONFIG.read_text()
    for name in ('TRITON', 'FRAME_ENGINE', 'API', 'SERVER', 'POSTGRES', 'EXPORT'):
        assert f'\nBENCH_DIGEST_B_{name}=' in text


def test_stack_b_pulls_and_retags_the_export_image_too() -> None:
    out = _run('--dry-run', 'images', 'b').stdout
    assert 'davidamacey/openprocessor-export@' in out
    assert 'opbench-b/export:0.7.0' in out


@pytest.mark.parametrize('stack', ['a', 'b', 'c'])
def test_purge_removes_only_the_stacks_project_and_its_volumes(stack: str) -> None:
    lines = _compose_lines(stack, 'purge')
    assert len(lines) == 1
    assert f'-p opbench-{stack}' in lines[0]
    assert ' down ' in lines[0]
    assert '--volumes' in lines[0]
    assert (
        f'label=com.docker.compose.project=opbench-{stack}'
        in _run('--dry-run', 'purge', stack).stdout
    )


@pytest.mark.parametrize('stack', ['a', 'b'])
def test_models_seed_the_pinned_set_and_run_the_stacks_own_install(stack: str) -> None:
    out = _run('--dry-run', 'models', stack).stdout
    assert 'scripts.research.bench3.models verify' in out
    assert f'seed --stack {stack}' in out
    assert 'models install --only' in out
    assert out.count('models install --only') == 2
    assert 'record --stack ' + stack in out


def test_stack_c_converts_the_pinned_onnx_with_its_own_converters_not_a_models_install() -> None:
    out = _run('--dry-run', 'models', 'c').stdout
    assert 'seed --stack c' in out
    assert (
        'models install' not in out
    )  # v0.8's install converts the publishers' checkpoints, not the pinned ONNX
    assert 'OP_ONNX_ASSET_SOURCE' not in out  # retired in v0.8
    assert '--trt-version none' in out
    assert 'docker run' not in out
    runs = [shlex.split(x.removeprefix('RUN:')) for x in out.splitlines() if ' model-export ' in x]
    assert len(runs) == 3
    for words in runs:
        assert 'run' in words
        assert words[words.index('--user') + 1].count(':') == 1
        assert words[words.index('--workdir') + 1] == '/app/export'
        assert 'PYTHONPATH=/app' in words
        assert words[words.index('convert') - 1].startswith('weights.')
        assert words[words.index('convert') + 1].startswith('/app/pytorch_models/bench_onnx/')
        assert words[words.index('--out') + 1].startswith('/app/models/.bench-convert/')
        assert words[words.index('--source-url') + 1].endswith('.onnx')
    assert [w[w.index('convert') - 1] for w in runs] == [
        'weights.yolo',
        'weights.scrfd',
        'weights.arcface',
    ]
    assert out.index('convert') < out.index(' place ') < out.index(' record ')


def test_stack_c_stops_when_its_conversions_cannot_be_read() -> None:
    done = _run('--dry-run', 'models', 'c', env={'PY': '/nonexistent/python'})
    assert done.returncode == 2
    assert 'could not read the conversions' in done.stderr
    assert ' record ' not in done.stdout


def test_stack_c_conversions_get_the_long_timeout() -> None:
    line = next(
        x for x in _run('--dry-run', 'models', 'c').stdout.splitlines() if ' model-export ' in x
    )
    assert 'timeout --kill-after=30s 3600' in line


def test_up_refuses_without_a_models_manifest() -> None:
    done = _run('up', 'a')
    assert done.returncode == 2
    assert 'models manifest' in done.stderr


def test_the_env_names_every_stacks_export_image() -> None:
    for stack in 'abc':
        assert f'OP_EXPORT_IMAGE=opbench-{stack}/export:' in _run('--dry-run', 'env', stack).stdout


def test_stack_a_builds_its_own_export_image() -> None:
    line = next(x for x in _compose_lines('a', 'images') if ' build ' in x)
    assert line.rstrip().endswith('triton-server frame-engine api model-export')


def _preload(done: subprocess.CompletedProcess[str], key: str) -> set[str]:
    line = next(x for x in done.stdout.splitlines() if x.strip().startswith(f'{key}='))
    return set(line.strip().split('=', 1)[1].split(','))


def test_the_default_model_set_is_the_detector_and_face_set() -> None:
    done = _run('--dry-run', 'env', 'c')
    assert done.returncode == 0, done.stderr
    assert _preload(done, 'OP_MODEL_PRELOAD') == {
        'yolov11_small_trt_end2end',
        'scrfd_10g_bnkps_uint8',
        'arcface_w600k_r50_uint8',
    }


@pytest.mark.parametrize('stack', ['b', 'c'])
def test_models_full_adds_the_encoder_and_the_ocr_pair(stack: str) -> None:
    done = _run('--dry-run', '--models', 'full', 'env', stack)
    assert done.returncode == 0, done.stderr
    expected = {
        'yolov11_small_trt_end2end',
        'scrfd_10g_bnkps_uint8',
        'arcface_w600k_r50_uint8',
        'pe_image_encoder',
        'pe_crop_encoder',
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
    }
    assert _preload(done, 'OP_MODEL_PRELOAD') == expected
    assert _preload(done, 'OP_TRITON_PRELOAD') == expected


def test_an_unknown_model_set_is_refused() -> None:
    done = _run('--dry-run', '--models', 'everything', 'env', 'c')
    assert done.returncode == 2
    assert 'default or full' in done.stderr

"""``export/build_pe_trt.sh`` (``make pe-build-trt``) never ships an FP32 engine silently (#277).

The FP16 bake or the FP16 plan build failing is a hard failure unless the caller
says ``ALLOW_FP32=1``; the uint8 input prefix is always applied; stubs stand in for
python and the plan builder (``export/build_pe_engine.py`` in the export image) so no GPU is
needed.
"""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

SCRIPT = REPO_ROOT / 'export' / 'build_pe_trt.sh'

PY_STUB = """#!/bin/bash
# stands in for the venv python: dispatches on the script basename
name="$(basename "$1")"
echo "py $*" >> "$STUB_LOG"
case "$name" in
  trt_utils.py)
    if [ "${STUB_BAKE:-fp16}" = "crash" ]; then echo "boom" >&2; exit 1; fi
    if [ "${STUB_BAKE:-fp16}" = "fp16" ]; then echo FP16MARK > "$3"; else cp "$2" "$3"; fi; echo "${STUB_BAKE:-fp16}" >&2; echo "$3" ;;
  uint8_input.py)
    if [ "${STUB_U8:-ok}" = "fail" ]; then echo "no uint8" >&2; exit 1; fi
    cp "$2" "$3"; echo "$3" ;;
  *) : ;;
esac
"""

BUILD_STUB = """#!/bin/bash
echo "build $*" >> "$STUB_LOG"
onnx=""
while [ $# -gt 0 ]; do case "$1" in --onnx) onnx="$2";; --plan) plan="$2";; esac; shift; done
if [ "${STUB_TRT:-ok}" = "fp16_fails" ] && grep -q FP16MARK "$onnx"; then exit 1; fi
echo plan > "$plan"
"""


def _run(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], str]:
    onnx = tmp_path / 'pe_image_encoder.onnx'
    onnx.write_text('FP32')
    py = tmp_path / 'py'
    py.write_text(PY_STUB)
    trt = tmp_path / 'build_pe_engine'
    trt.write_text(BUILD_STUB)
    py.chmod(0o755)
    trt.chmod(0o755)
    log = tmp_path / 'calls.log'
    log.touch()
    full = {
        **os.environ,
        'ONNX_PATH': str(onnx),
        'MODELS_DIRS': str(tmp_path / 'models'),
        'PYTHON': str(py),
        'PE_BUILD': str(trt),
        'STUB_LOG': str(log),
        **env,
    }
    done = subprocess.run(
        ['bash', str(SCRIPT)], env=full, capture_output=True, text=True, check=False
    )
    return done, log.read_text()


def test_clean_fp16_build_installs_the_plan_with_uint8_input(tmp_path: Path) -> None:
    done, calls = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert 'uint8_input.py' in calls
    assert (tmp_path / 'models/pe_image_encoder/1/model.plan').exists()
    assert 'fp16' in done.stdout


def test_fp16_trtexec_failure_fails_loudly_and_installs_nothing(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, STUB_TRT='fp16_fails')
    assert done.returncode != 0
    assert 'FP16' in done.stderr
    assert 'ALLOW_FP32=1' in done.stderr
    assert calls.count('\nbuild ') + calls.startswith('build ') == 1  # no silent second, FP32 build
    assert not (tmp_path / 'models/pe_image_encoder/1/model.plan').exists()


def test_bake_falling_back_to_fp32_fails_loudly(tmp_path: Path) -> None:
    done, _ = _run(tmp_path, STUB_BAKE='fp32')
    assert done.returncode != 0
    assert 'ALLOW_FP32=1' in done.stderr
    assert not (tmp_path / 'models/pe_image_encoder/1/model.plan').exists()


def test_uint8_prefix_failure_fails_loudly(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, STUB_U8='fail')
    assert done.returncode != 0
    assert 'uint8' in done.stderr
    assert 'build ' not in calls


@pytest.mark.parametrize('extra', [{'STUB_TRT': 'fp16_fails'}, {'STUB_BAKE': 'fp32'}])
def test_explicit_opt_in_still_builds_fp32_and_says_so(
    tmp_path: Path, extra: dict[str, str]
) -> None:
    done, _ = _run(tmp_path, ALLOW_FP32='1', **extra)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / 'models/pe_image_encoder/1/model.plan').exists()
    assert 'FP32' in done.stderr


def _crop_run(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], str]:
    return _run(tmp_path, PE_ROLE='crop', **env)


@pytest.mark.parametrize(
    ('size', 'env'),
    [('224', {}), ('224', {'PE_CROP_SIZE': '224'}), ('336', {'PE_CROP_SIZE': '336'})],
)
def test_the_crop_engine_is_built_at_pe_crop_size(
    tmp_path: Path, size: str, env: dict[str, str]
) -> None:
    onnx = tmp_path / 'pe_crop_encoder.onnx'
    onnx.write_text('FP32')
    done, calls = _crop_run(tmp_path, ONNX_PATH=str(onnx), **env)
    assert done.returncode == 0, done.stderr
    assert f'x3x{size}x{size}' in calls
    other = '336' if size == '224' else '224'
    assert f'x3x{other}x{other}' not in calls


@pytest.mark.parametrize('bad', ['300', 'abc'])
def test_the_crop_build_refuses_another_size_before_building(tmp_path: Path, bad: str) -> None:
    done, calls = _crop_run(tmp_path, PE_CROP_SIZE=bad)
    assert done.returncode == 2
    assert 'PE_CROP_SIZE must be 224 or 336' in done.stderr
    assert 'build ' not in calls


def test_the_frame_build_ignores_pe_crop_size(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, PE_CROP_SIZE='300')
    assert done.returncode == 0, done.stderr
    assert 'x3x336x336' in calls


DOCKER_STUB = """#!/bin/bash
echo "API_GPU_ID=${API_GPU_ID-unset} docker $*" >> "$STUB_LOG"
for a in "$@"; do case "$a" in --plan) next=1; continue;; esac
  if [ "${next:-0}" = 1 ]; then plan="$a"; next=0; fi; done
[ -n "${plan:-}" ] && echo plan > "$STUB_MODELS/$(basename "$plan")"
exit 0
"""


def _docker_run(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], str]:
    """No PE_BUILD: the script reaches the builder through `docker compose run ... model-export`."""
    onnx = tmp_path / 'pe_image_encoder.onnx'
    onnx.write_text('FP32')
    py = tmp_path / 'py'
    py.write_text(PY_STUB)
    py.chmod(0o755)
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    docker = bindir / 'docker'
    docker.write_text(DOCKER_STUB)
    docker.chmod(0o755)
    models = tmp_path / 'models'
    models.mkdir()
    log = tmp_path / 'calls.log'
    log.touch()
    full = {
        **os.environ,
        'PATH': f'{bindir}:{os.environ["PATH"]}',
        'ONNX_PATH': str(onnx),
        'MODELS_DIRS': str(models),
        'PYTHON': str(py),
        'STUB_LOG': str(log),
        'STUB_MODELS': str(models),
        **env,
    }
    full.pop('PE_BUILD', None)
    done = subprocess.run(
        ['bash', str(SCRIPT)], env=full, capture_output=True, text=True, check=False
    )
    return done, log.read_text()


def test_the_default_build_runs_in_the_export_image_on_the_triton_card(tmp_path: Path) -> None:
    done, calls = _docker_run(tmp_path, FRAME_ENGINE_GPU_ID='1,2')
    assert done.returncode == 0, done.stderr
    line = next(c for c in calls.splitlines() if 'docker' in c)
    assert line.startswith('API_GPU_ID=1 docker compose run --rm --no-deps -T model-export ')
    assert 'python /app/export/build_pe_engine.py' in line
    assert (
        '--onnx /app/models/pe_image_encoder.onnx --plan /app/models/pe_image_encoder.plan' in line
    )
    assert '--min-shapes images:1x3x336x336 --opt-shapes images:8x3x336x336' in line
    assert '--max-shapes images:32x3x336x336 --workspace-gb 8' in line
    assert 'triton-server' not in calls
    assert (tmp_path / 'models/pe_image_encoder/1/model.plan').exists()
    assert not (tmp_path / 'models/pe_image_encoder.onnx').exists()  # the staging copy is cleaned


def test_the_default_build_uses_card_zero_without_a_triton_card_setting(tmp_path: Path) -> None:
    done, calls = _docker_run(tmp_path, FRAME_ENGINE_GPU_ID='')
    assert done.returncode == 0, done.stderr
    assert 'API_GPU_ID=0 docker compose run' in calls


@pytest.mark.parametrize('target', ['pe-build-trt', 'pe-build-crop-trt'])
def test_the_make_targets_pass_the_triton_card_and_name_no_triton_build(target: str) -> None:
    done = subprocess.run(
        ['make', '-n', target, 'FRAME_ENGINE_GPU_ID=1,2'],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert 'FRAME_ENGINE_GPU_ID=1,2' in done.stdout
    assert 'bash export/build_pe_trt.sh' in done.stdout
    assert 'trtexec' not in done.stdout
    assert 'triton-server' not in done.stdout

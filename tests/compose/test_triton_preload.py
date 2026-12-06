"""One setting, ``OP_TRITON_PRELOAD``, names the models Triton loads at start.

docker-compose.yml passes ``/opt/openprocessor/start.sh`` plus every flag that is not
``--load-model``; the script turns the list into ``--load-model`` flags and execs ``tritonserver``
(docs/design/deployment_profiles_plan.md, section 6.1). Triton loads only the ``--load-model`` models
in explicit mode: https://github.com/triton-inference-server/server/blob/r26.11/docs/user_guide/model_management.md
"""

from __future__ import annotations

import os
import stat
import subprocess
from typing import TYPE_CHECKING

import pytest

from compose._helpers import REPO_ROOT, _services, default_triton_preload


if TYPE_CHECKING:
    from pathlib import Path

START = REPO_ROOT / 'docker' / 'triton' / 'start.sh'
DOCKERFILE = REPO_ROOT / 'Dockerfile.triton'


def _command() -> list[str]:
    return [str(a) for a in _services()['triton-server']['command']]


def _run_start(
    tmp_path: Path, preload: str | None, *flags: str
) -> subprocess.CompletedProcess[str]:
    """Run start.sh with a stand-in ``tritonserver`` that prints the flags it was given."""
    stub = tmp_path / 'tritonserver'
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    env = {'PATH': f'{tmp_path}:/usr/bin:/bin'}
    if preload is not None:
        env['OP_TRITON_PRELOAD'] = preload
    return subprocess.run(
        ['bash', str(START), *flags],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env=env,
    )


def test_the_command_is_the_start_script_and_no_load_model_flag() -> None:
    command = _command()
    assert command[0] == '/opt/openprocessor/start.sh'
    assert not [a for a in command if a.startswith('--load-model')]


def test_every_flag_of_the_old_command_but_the_load_flags_is_kept() -> None:
    assert set(_command()[1:]) == {
        '--model-store=/models',
        '--backend-config=default-max-batch-size=128',
        '--strict-model-config=false',
        '--grpc-keepalive-permit-without-calls=true',
        '--grpc-http2-min-recv-ping-interval-without-data=20000',
        '--model-control-mode=explicit',
        '--exit-on-error=false',
        '--strict-readiness=false',
        '--allow-client-shm=true',
        '--log-verbose=0',
        '--log-info=true',
    }


def test_the_default_list_is_the_full_set_the_api_can_call() -> None:
    assert default_triton_preload() == [
        'yolov11_small_trt_end2end',
        'scrfd_10g_bnkps',
        'arcface_w600k_r50',
        'scrfd_10g_bnkps_uint8',
        'arcface_w600k_r50_uint8',
        'mobileclip2_s2_image_encoder',
        'mobileclip2_s2_text_encoder',
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
        'pe_image_encoder',
        'pe_crop_encoder',
        'pe_text_encoder',
        'identity_text_detector',
    ]


def test_the_default_list_names_only_models_of_the_repository() -> None:
    for name in default_triton_preload():
        assert (REPO_ROOT / 'models' / name / 'config.pbtxt').is_file(), name


def test_the_script_turns_the_list_into_load_flags_after_the_server_flags(tmp_path: Path) -> None:
    done = _run_start(
        tmp_path, ' a_model , b-model,,c.v2 ', '--model-store=/models', '--log-info=true'
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        '--model-store=/models',
        '--log-info=true',
        '--load-model=a_model',
        '--load-model=b-model',
        '--load-model=c.v2',
    ]


@pytest.mark.parametrize('preload', [None, '', ' , '])
def test_an_empty_list_loads_nothing(tmp_path: Path, preload: str | None) -> None:
    done = _run_start(tmp_path, preload, '--model-store=/models')
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ['--model-store=/models']


@pytest.mark.parametrize('bad', ['a;b', 'a b', '--log-verbose=9', '$(id)', '../x'])
def test_a_name_that_is_not_a_model_name_stops_the_container(tmp_path: Path, bad: str) -> None:
    done = _run_start(tmp_path, f'ok,{bad}', '--model-store=/models')
    assert done.returncode == 64
    assert done.stdout == ''
    assert 'not a model name' in done.stderr


def test_the_script_execs_the_server_so_it_stays_pid_1() -> None:
    last = [ln for ln in START.read_text().splitlines() if ln.strip() and not ln.startswith('#')][
        -1
    ]
    assert last.startswith('exec tritonserver ')


def test_the_script_is_executable_in_the_tree() -> None:
    assert START.stat().st_mode & stat.S_IXUSR
    assert os.access(START, os.X_OK)


def test_the_image_copies_the_script_and_keeps_nvidias_entrypoint() -> None:
    lines = [
        ln.strip() for ln in DOCKERFILE.read_text().splitlines() if not ln.lstrip().startswith('#')
    ]
    assert 'COPY --chmod=0755 docker/triton/start.sh /opt/openprocessor/start.sh' in lines
    assert not [ln for ln in lines if ln.startswith('ENTRYPOINT')]
    assert lines.index('USER triton-server') < len(lines) - 1


def test_the_build_context_keeps_the_script() -> None:
    ignored = (REPO_ROOT / '.dockerignore').read_text()
    assert 'docker/triton' not in ignored

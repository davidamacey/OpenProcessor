"""install_steps_check.sh: argument handling and the report shape, with docker stubbed (plan 11 section 2.4).

The stub is a PATH shim like tests/installer/shims/docker: it logs every call to $SHIM_LOG and answers from
$SHIM_STATE. Nothing here touches a daemon, a GPU or an image.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / 'scripts' / 'release' / 'install_steps_check.sh'

# `engines needed` lists two models; build_engines.py keeps its stdin in built.<n>; SHIM_FAIL is a substring of a
# call's arguments that makes it exit 1.
DOCKER_STUB = r"""#!/bin/bash
echo "$*" >> "$SHIM_LOG"
case "$1" in
    image) [[ -e "$SHIM_STATE/missing_image" ]] && exit 1; exit 0 ;;
    stats) echo "1.5GiB / 96GiB"; exit 0 ;;
    rm | exec | inspect)
        [[ $1 == inspect ]] && echo true
        exit 0
        ;;
    run)
        case "$*" in
            *"engines needed"*)
                [[ -e "$SHIM_STATE/empty_needed" ]] && exit 0
                echo '{"model": "m_one", "version": 1, "family": "yolo", "precision": "fp16", "profiles": [{"min": [640, 640], "opt": [640, 640], "max": [640, 640]}], "max_batch": 8, "opt_batch": 4, "required": false}'
                echo '{"model": "m_two", "version": 1, "family": "yolo", "precision": "fp16", "profiles": [{"min": [640, 640], "opt": [640, 640], "max": [640, 640]}], "max_batch": 8, "opt_batch": 4, "required": false}'
                ;;
        esac
        # A failing call still printed its output first: the step's exit code is what must stop the engine builds.
        if [[ -n ${SHIM_FAIL:-} && "$*" == *"$SHIM_FAIL"* ]]; then
            exit 1
        fi
        case "$*" in
            *build_engines.py*)
                n=$(ls "$SHIM_STATE" | grep -c '^built\.')
                cat > "$SHIM_STATE/built.$n"
                sleep 1.2
                ;;
            *) sleep 0.1 ;;
        esac
        exit 0
        ;;
esac
exit 0
"""


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    docker = bin_dir / 'docker'
    docker.write_text(DOCKER_STUB)
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    state = tmp_path / 'state'
    state.mkdir()
    return {
        **os.environ,
        'PATH': f'{bin_dir}:{os.environ["PATH"]}',
        'SHIM_LOG': str(tmp_path / 'docker.log'),
        'SHIM_STATE': str(state),
        'OP_IMAGE_REPO': 'example',
    }


def run(env: dict[str, str], tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    args = [
        '--models-dir',
        str(tmp_path / 'scratch' / 'models'),
        '--image-tag',
        'abc123',
        '--gpu',
        '1',
    ]
    return subprocess.run(
        ['bash', str(SCRIPT), *args, '--sample-interval', '1', *extra],
        env=env, capture_output=True, text=True, check=False, timeout=120,
    )  # fmt: skip


def report(tmp_path: Path) -> dict:
    return json.loads((tmp_path / 'scratch' / 'install_steps_report.json').read_text())


def calls(env: dict[str, str]) -> list[str]:
    return Path(env['SHIM_LOG']).read_text().splitlines()


def test_help_lists_every_input_and_exits_zero() -> None:
    done = subprocess.run(
        ['bash', str(SCRIPT), '--help'], capture_output=True, text=True, check=False, timeout=60
    )
    assert done.returncode == 0
    for word in ('--models-dir', '--image-tag', '--gpu', '--memory', '96g', 'peak_mib'):
        assert word in done.stdout


@pytest.mark.parametrize(
    ('drop', 'message'),
    [
        ('--models-dir', '--models-dir is required'),
        ('--image-tag', '--image-tag is required'),
        ('--gpu', '--gpu is required'),
    ],
)
def test_a_missing_required_input_is_refused(drop: str, message: str, tmp_path: Path) -> None:
    full = ['--models-dir', str(tmp_path / 'm'), '--image-tag', 't', '--gpu', '0']
    i = full.index(drop)
    done = subprocess.run(
        ['bash', str(SCRIPT), *full[:i], *full[i + 2 :]],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 2
    assert message in done.stderr


@pytest.mark.parametrize(
    ('extra', 'message'),
    [
        (['--gpu', 'one'], 'GPU index'),
        (['--memory', 'lots'], '--memory must be a size'),
        (['--step-timeout', '0'], 'whole seconds'),
        (['--group', 'nope'], 'unknown model group'),
        (['--bogus'], 'unknown option'),
    ],
)
def test_a_bad_value_is_refused_before_any_container_runs(
    env: dict[str, str], tmp_path: Path, extra: list[str], message: str
) -> None:
    done = run(env, tmp_path, *extra)
    assert done.returncode == 2
    assert message in done.stderr
    assert (
        not any(c.startswith('run ') for c in calls(env))
        if Path(env['SHIM_LOG']).exists()
        else True
    )


def test_a_missing_image_is_refused(env: dict[str, str], tmp_path: Path) -> None:
    (Path(env['SHIM_STATE']) / 'missing_image').touch()
    done = run(env, tmp_path)
    assert done.returncode == 2
    assert 'image not found locally: example/openprocessor-export:abc123' in done.stderr


def test_a_full_run_reports_every_step_with_time_and_peak_memory(
    env: dict[str, str], tmp_path: Path
) -> None:
    done = run(env, tmp_path)
    assert done.returncode == 0, done.stderr
    rep = report(tmp_path)
    assert (rep['schema'], rep['image_tag'], rep['gpu'], rep['memory'], rep['ok']) == (
        1,
        'abc123',
        1,
        '96g',
        True,
    )
    assert [(s['step'], s['model']) for s in rep['steps']] == [
        ('preflight_image', None),
        ('preflight_seed', None),
        ('preflight_profile', None),
        ('weights', 'yolov11_small_trt_end2end'),
        ('weights', 'yolo26_small_trt'),
        ('needed', None),
        ('engine', 'm_one'),
        ('engine', 'm_two'),
        ('preload', 'm_one'),
    ]
    for step in rep['steps']:
        assert step['exit'] == 0
        assert isinstance(step['seconds'], int)
    engines = [s for s in rep['steps'] if s['step'] == 'engine']
    assert all(s['peak_mib'] == 1536 for s in engines)
    assert all(s['seconds'] >= 1 for s in engines)


def test_each_container_gets_the_gpu_and_the_memory_cap_and_no_compose(
    env: dict[str, str], tmp_path: Path
) -> None:
    run(env, tmp_path, '--memory', '48g')
    runs = [c for c in calls(env) if c.startswith('run ') and ' -d ' not in c]
    assert runs
    for call in runs:
        assert '--gpus device=1' in call
        assert '--memory 48g --memory-swap 48g ' in call
    assert not any('compose' in c for c in calls(env))
    assert any(
        'python /app/export/install_weights.py --models-dir /app/models yolo26_small_trt' in c
        for c in runs
    )
    assert any(
        'example/openprocessor-frame-engine:abc123 engines needed --all --model-dir /models' in c
        for c in runs
    )


def test_each_engine_build_gets_only_its_own_model_on_stdin(
    env: dict[str, str], tmp_path: Path
) -> None:
    run(env, tmp_path)
    built = sorted(Path(env['SHIM_STATE']).glob('built.*'))
    assert [p.read_text().count('\n') for p in built] == [1, 1]
    assert '"m_one"' in built[0].read_text()
    assert '"m_two"' in built[1].read_text()


def test_the_preload_starts_the_engine_image_with_one_model(
    env: dict[str, str], tmp_path: Path
) -> None:
    run(env, tmp_path, '--preload-model', 'm_two')
    started = [c for c in calls(env) if c.startswith('run -d')]
    assert len(started) == 1
    assert 'OP_FRAME_ENGINE_PRELOAD=m_two' in started[0]
    assert any(c.startswith('rm -fv opcheck-') for c in calls(env))


def test_skip_preload_leaves_the_step_out(env: dict[str, str], tmp_path: Path) -> None:
    run(env, tmp_path, '--skip-preload')
    assert 'preload' not in {s['step'] for s in report(tmp_path)['steps']}


def test_a_failing_step_is_recorded_and_fails_the_run_but_the_others_still_run(
    env: dict[str, str], tmp_path: Path
) -> None:
    # the weights call of one model: its name alone is also in the preload list every engine container is given
    env['SHIM_FAIL'] = '/app/models yolo26_small_trt'
    done = run(env, tmp_path)
    assert done.returncode == 1
    rep = report(tmp_path)
    assert rep['ok'] is False
    by = {(s['step'], s['model']): s['exit'] for s in rep['steps']}
    assert by[('weights', 'yolo26_small_trt')] == 1
    assert by[('engine', 'm_two')] == 0


def test_a_failing_needed_step_builds_no_engine(env: dict[str, str], tmp_path: Path) -> None:
    env['SHIM_FAIL'] = 'engines needed'
    done = run(env, tmp_path)
    assert done.returncode == 1
    steps = {s['step'] for s in report(tmp_path)['steps']}
    assert 'engine' not in steps
    assert 'preload' not in steps


def needed_call(env: dict[str, str]) -> str:
    return next(c for c in calls(env) if 'engines needed' in c)


def test_engines_needed_gets_the_preload_of_the_selected_groups_and_the_executor(
    env: dict[str, str], tmp_path: Path
) -> None:
    done = run(env, tmp_path, '--group', 'faces', '--executor', 'tensorrt')
    assert done.returncode == 0, done.stderr
    call = needed_call(env)
    assert '-e OP_FRAME_ENGINE_MODEL_DIR=/models' in call
    # the faces group installs the uint8 pair and the two models of the face landmarker (scripts/lib/model_groups.sh)
    preload = 'scrfd_10g_bnkps_uint8,arcface_w600k_r50_uint8,facemesh_v2,blendshape_v2'
    assert f'-e OP_FRAME_ENGINE_PRELOAD={preload} ' in call
    assert '-e OP_FRAME_ENGINE_EXECUTOR=tensorrt' in call


def test_the_executor_defaults_to_the_installers_auto_and_precisions_pass_through(
    env: dict[str, str], tmp_path: Path
) -> None:
    env['OP_FRAME_ENGINE_YOLO_PRECISION'] = 'fp16'
    run(env, tmp_path)
    call = needed_call(env)
    assert '-e OP_FRAME_ENGINE_EXECUTOR=auto' in call
    assert '-e OP_FRAME_ENGINE_YOLO_PRECISION=fp16' in call
    assert 'FACES_PRECISION' not in call


def test_a_bad_executor_is_refused(env: dict[str, str], tmp_path: Path) -> None:
    done = run(env, tmp_path, '--executor', 'cuda')
    assert done.returncode == 2
    assert '--executor must be' in done.stderr


def test_an_empty_engine_list_under_tensorrt_fails_closed(
    env: dict[str, str], tmp_path: Path
) -> None:
    (Path(env['SHIM_STATE']) / 'empty_needed').touch()
    done = run(env, tmp_path, '--executor', 'tensorrt')
    assert done.returncode == 1
    assert 'engines needed listed no engine' in done.stderr
    assert 'OP_FRAME_ENGINE_PRELOAD' in done.stderr
    rep = report(tmp_path)
    assert rep['ok'] is False
    assert [s['exit'] for s in rep['steps'] if s['step'] == 'needed'] == [1]


def test_an_empty_engine_list_under_rust_is_correct_and_said_so(
    env: dict[str, str], tmp_path: Path
) -> None:
    (Path(env['SHIM_STATE']) / 'empty_needed').touch()
    done = run(env, tmp_path, '--executor', 'rust')
    assert done.returncode == 0, done.stderr
    rep = report(tmp_path)
    assert rep['ok'] is True
    assert rep['note'] == 'no engines: rust executor'
    assert not any('build_engines.py' in c for c in calls(env))


def test_the_installers_preflight_steps_run_first_each_with_its_own_row(
    env: dict[str, str], tmp_path: Path
) -> None:
    done = run(env, tmp_path)
    assert done.returncode == 0, done.stderr
    rows = [s['step'] for s in report(tmp_path)['steps']]
    assert rows[:3] == ['preflight_image', 'preflight_seed', 'preflight_profile']
    assert rows[3] == 'weights'
    seed = next(c for c in calls(env) if 'sync_model_seed.py' in c)
    assert '--entrypoint python' in seed
    assert '/opt/openprocessor/model_repo_seed /app/models' in seed
    assert any('export.preflight' in c for c in calls(env))
    assert any('generate_all_configs' in c for c in calls(env))


def test_a_failing_seed_stops_before_any_weights_step(env: dict[str, str], tmp_path: Path) -> None:
    env['SHIM_FAIL'] = 'sync_model_seed.py'
    done = run(env, tmp_path)
    assert done.returncode == 1
    rows = [(s['step'], s['exit']) for s in report(tmp_path)['steps']]
    assert ('preflight_seed', 1) in rows
    assert not any(step == 'weights' for step, _ in rows)

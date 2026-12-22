"""The `engines` model group: the TensorRT engines the frame engine's settings need are built at install.

Plan 09 section 4.3 (card T4). The group runs last, after every weights group; `--executor rust` leaves it out;
`models engines` and `models repair` build and check; a failed `engines check` fails the repair. Offline: ``dc``
is a stub that prints its arguments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

GROUPS = REPO_ROOT / 'scripts' / 'lib' / 'model_groups.sh'
MODEL_SETUP = REPO_ROOT / 'scripts' / 'lib' / 'model_setup.sh'
CLI = REPO_ROOT / 'scripts' / 'lib' / 'cli_core.sh'
LIBRARY = 'core cropwright render'


def _groups(bash, env: str = '') -> list[str]:
    done = bash(f'source "{GROUPS}"; {env} model_setup_groups_for_tiers "{LIBRARY}"')
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_the_engines_group_runs_last_by_default(bash) -> None:
    assert _groups(bash)[-1] == 'engines'
    assert _groups(bash, 'OP_FRAME_ENGINE_EXECUTOR=auto')[-1] == 'engines'
    assert _groups(bash, 'OP_FRAME_ENGINE_EXECUTOR=tensorrt')[-1] == 'engines'


def test_the_engines_group_follows_every_weights_group(bash) -> None:
    groups = _groups(bash)
    weights = [g for g in groups if g != 'engines']
    assert groups == [*weights, 'engines']


def test_the_rust_executor_leaves_the_engines_group_out(bash) -> None:
    assert 'engines' not in _groups(bash, 'OP_FRAME_ENGINE_EXECUTOR=rust')


@pytest.mark.parametrize('families', ['yolo=tensorrt', 'faces=rust,yolo=auto'])
def test_a_family_that_asks_for_tensorrt_brings_the_group_back_under_rust(
    bash, families: str
) -> None:
    env = f'OP_FRAME_ENGINE_EXECUTOR=rust OP_FRAME_ENGINE_EXECUTOR_FAMILIES={families}'
    assert 'engines' in _groups(bash, env)


def test_families_on_rust_keep_the_group_out_under_rust(bash) -> None:
    env = 'OP_FRAME_ENGINE_EXECUTOR=rust OP_FRAME_ENGINE_EXECUTOR_FAMILIES=yolo=rust,faces=rust'
    assert 'engines' not in _groups(bash, env)


def test_an_unknown_executor_is_refused_naming_the_value(bash) -> None:
    done = bash(
        f'source "{GROUPS}"; OP_FRAME_ENGINE_EXECUTOR=trt model_setup_groups_for_tiers "{LIBRARY}"'
    )
    assert done.returncode == 2
    assert 'OP_FRAME_ENGINE_EXECUTOR=trt: not one of auto, rust, tensorrt' in done.stderr


def test_the_group_names_no_repository_model(bash) -> None:
    done = bash(f'source "{GROUPS}"; model_setup_group_models engines')
    assert done.stdout.strip() == ''
    done = bash(f'source "{GROUPS}"; model_setup_required_models "{LIBRARY}"')
    assert 'engines' not in done.stdout


def _dry_steps(bash, tmp_path: Path, env: str = '') -> list[str]:
    script = (
        f'source "{MODEL_SETUP}"; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; OP_DRY_RUN=1; '
        f'{"export " + env + ";" if env else ""} dc() {{ echo "dc $*"; }}; model_setup_run_groups "{LIBRARY}"'
    )
    done = bash(script)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_the_dry_run_plans_the_needed_list_then_the_build_after_the_weights(
    bash, tmp_path: Path
) -> None:
    lines = _dry_steps(bash, tmp_path)
    steps = [ln for ln in lines if ln.startswith('DRY: step ')]
    assert steps[-1] == 'DRY: step engines_build:'
    assert steps[-2] != steps[-1]
    tail = lines[lines.index('DRY: step engines_build:') + 1 :]
    assert tail[0] == 'dc run --rm -T frame-engine engines needed --all --model-dir /models'
    assert tail[1].startswith(
        'dc run --rm --no-deps -T engine-build python /app/export/trt/build_engines.py'
    )
    assert '--needed -' in tail[1]
    assert '--prune' in tail[1]
    assert '--rebuild' not in tail[1]
    last_weights = max(i for i, ln in enumerate(lines) if ln.endswith('_weights:'))
    assert last_weights < lines.index('DRY: step engines_build:')


def test_the_rust_executor_plans_no_engine_step(bash, tmp_path: Path) -> None:
    lines = _dry_steps(bash, tmp_path, 'OP_FRAME_ENGINE_EXECUTOR=rust')
    assert not any('engine' in ln and 'step' in ln for ln in lines)
    assert not any('build_engines' in ln for ln in lines)


def test_a_rebuild_passes_the_flag_to_the_builder(bash, tmp_path: Path) -> None:
    lines = _dry_steps(bash, tmp_path, 'MODEL_SETUP_ENGINES_REBUILD=1')
    assert any('build_engines.py' in ln and '--rebuild' in ln for ln in lines)


def test_the_list_and_the_check_cover_every_installed_model_not_the_start_list(
    bash, tmp_path: Path
) -> None:
    # The start list leaves the encoder family the install does not serve by default out; that family needs
    # its engines too, or the switch to it is refused.
    script = (
        f'source "{MODEL_SETUP}"; dc() {{ echo "dc $*" >> "{tmp_path}/calls"; }}; '
        '_ms_engines_needed; model_setup_engines_check'
    )
    assert bash(script).returncode == 0
    calls = (tmp_path / 'calls').read_text().splitlines()
    assert calls == [
        'dc run --rm -T frame-engine engines needed --all --model-dir /models',
        'dc run --rm --no-deps -T frame-engine engines check --all --model-dir /models',
    ]


def _build_script(tmp_path: Path, needed_rc: int, build_rc: int) -> str:
    return (
        f'source "{MODEL_SETUP}"; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; sleep() {{ :; }}; '
        f'dc() {{ echo "dc $*" >> "{tmp_path}/calls"; '
        f'case "$*" in *engines\\ needed*) echo \'{{"model":"m"}}\'; return {needed_rc};; '
        f'*build_engines*) cat > "{tmp_path}/stdin"; return {build_rc};; esac; }}; '
        'model_setup_run_groups core engines; echo "rc=$?"'
    )


def test_the_builder_reads_the_engines_list_on_its_stdin(bash, tmp_path: Path) -> None:
    done = bash(_build_script(tmp_path, 0, 0))
    assert 'rc=0' in done.stdout
    assert (tmp_path / 'stdin').read_text() == '{"model":"m"}\n'


def test_a_failed_list_fails_the_step_and_builds_nothing(bash, tmp_path: Path) -> None:
    done = bash(_build_script(tmp_path, 2, 0))
    assert 'failed_groups=engines' in done.stdout
    assert 'build_engines' not in (tmp_path / 'calls').read_text()


def test_a_failed_build_fails_the_group(bash, tmp_path: Path) -> None:
    done = bash(_build_script(tmp_path, 0, 1))
    assert 'failed_groups=engines' in done.stdout
    assert 'rc=1' in done.stdout


# ---- a single group builds its own engines -----------------------------------------------------

_LISTED = (
    '{"model": "mobileclip2_s2_image_encoder", "version": 1, "precision": "fp16"}\\n'
    '{"model": "pe_image_encoder", "version": 1, "precision": "fp16"}\\n'
    '{"model": "mobileclip2_s2_image_encoder", "version": 1, "precision": "fp32"}\\n'
)


def _group_script(tmp_path: Path, group: str, env: str = '', build_rc: int = 0) -> str:
    return (
        f'source "{MODEL_SETUP}"; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; sleep() {{ :; }}; '
        f'{"export " + env + ";" if env else ""} '
        f'dc() {{ echo "dc $*" >> "{tmp_path}/calls"; '
        f'case "$*" in *engines\\ needed*) printf \'{_LISTED}\';; '
        f'*build_engines*) cat >> "{tmp_path}/stdin"; return {build_rc};; esac; }}; '
        f'model_setup_run_groups core {group}; echo "rc=$?"'
    )


def test_a_single_group_install_builds_that_groups_engines_only(bash, tmp_path: Path) -> None:
    done = bash(_group_script(tmp_path, 'mobileclip'))
    assert 'rc=0' in done.stdout, done.stdout + done.stderr
    calls = (tmp_path / 'calls').read_text()
    assert 'install_weights.py' in calls
    assert calls.index('install_weights.py') < calls.index('build_engines.py')
    lines = (tmp_path / 'stdin').read_text().splitlines()
    assert len(lines) == 2
    assert all('"model": "mobileclip2_s2_image_encoder"' in ln for ln in lines)


@pytest.mark.parametrize(
    'env', ['OP_FRAME_ENGINE_EXECUTOR=tensorrt', 'OP_FRAME_ENGINE_EXECUTOR=auto']
)
def test_a_single_group_install_builds_engines_when_the_executor_is_tensorrt_or_auto(
    bash, tmp_path: Path, env: str
) -> None:
    bash(_group_script(tmp_path, 'pe', env))
    assert 'build_engines.py' in (tmp_path / 'calls').read_text()


def test_a_single_group_install_builds_no_engine_under_the_rust_executor(
    bash, tmp_path: Path
) -> None:
    done = bash(_group_script(tmp_path, 'mobileclip', 'OP_FRAME_ENGINE_EXECUTOR=rust'))
    assert 'rc=0' in done.stdout
    assert 'engines needed' not in (tmp_path / 'calls').read_text()


def test_the_engines_group_run_alone_builds_everything_once(bash, tmp_path: Path) -> None:
    bash(_group_script(tmp_path, 'engines'))
    # one builder run per model, and every listed engine handed to the builder exactly once
    assert (tmp_path / 'calls').read_text().count('build_engines.py') == 2
    built = sorted((tmp_path / 'stdin').read_text().splitlines())
    assert built == sorted(_LISTED.replace('\\n', '\n').splitlines())


def test_a_failed_engine_build_of_a_single_group_fails_the_install(bash, tmp_path: Path) -> None:
    done = bash(_group_script(tmp_path, 'mobileclip', build_rc=1))
    assert 'failed_groups=mobileclip_engines' in done.stdout
    assert 'rc=1' in done.stdout


def test_a_group_with_nothing_for_the_listed_models_builds_nothing(bash, tmp_path: Path) -> None:
    done = bash(_group_script(tmp_path, 'ocr'))
    assert 'rc=0' in done.stdout
    assert 'build_engines.py' not in (tmp_path / 'calls').read_text()


def test_the_dry_run_of_a_single_group_plans_its_engine_step(bash, tmp_path: Path) -> None:
    script = (
        f'source "{MODEL_SETUP}"; OP_DIR="{tmp_path}"; mkdir -p "{tmp_path}/.install"; OP_DRY_RUN=1; '
        'dc() { echo "dc $*"; }; model_setup_run_groups core mobileclip'
    )
    out = bash(script).stdout
    assert 'DRY: step mobileclip_weights:' in out
    assert 'DRY: step mobileclip_engines:' in out
    assert out.index('mobileclip_weights') < out.index('mobileclip_engines')


# ---- the CLI -----------------------------------------------------------------------------------


def _cli(bash, tmp_path: Path, env_lines: str, call: str, check_rc: int = 0) -> str:
    (tmp_path / '.env').write_text(env_lines)
    script = (
        f'source "{MODEL_SETUP}"; source "{CLI}"; PROJECT_DIR="{tmp_path}"; SCRIPT_DIR="{REPO_ROOT}/scripts"; '
        'log_error() { echo "ERROR $*"; }; log_info() { :; }; log_success() { :; }; log_warn() { echo "WARN $*"; }; '
        '_env_value() { awk -F= -v k="$1" \'$1 == k { print substr($0, length(k) + 2) }\' "$PROJECT_DIR/.env"; }; '
        f'dc() {{ echo "dc $*" >> "{tmp_path}/calls"; case "$*" in *engines\\ check*) return {check_rc};; esac; }}; '
        'compose_python_service() { echo api-py; }; '
        'model_setup_run_groups() { echo "groups only=${2:-} rebuild=${MODEL_SETUP_ENGINES_REBUILD:-}" '
        f'>> "{tmp_path}/calls"; }}; {call}; echo "rc=$?"'
    )
    done = bash(script)
    return done.stdout + done.stderr


def test_models_engines_runs_only_the_engines_group_and_restarts_the_engine(
    bash, tmp_path: Path
) -> None:
    out = _cli(bash, tmp_path, 'OP_FRAME_ENGINE_EXECUTOR=auto\n', 'cmd_models engines')
    assert 'rc=0' in out
    calls = (tmp_path / 'calls').read_text()
    assert 'groups only=engines rebuild=0' in calls
    assert 'engines check' in calls
    assert 'restart frame-engine' in calls


def test_models_engines_rebuild_passes_the_flag(bash, tmp_path: Path) -> None:
    _cli(bash, tmp_path, '', 'cmd_models engines --rebuild')
    assert 'rebuild=1' in (tmp_path / 'calls').read_text()


def test_models_engines_is_refused_when_every_family_is_on_rust(bash, tmp_path: Path) -> None:
    out = _cli(bash, tmp_path, 'OP_FRAME_ENGINE_EXECUTOR=rust\n', 'cmd_models engines')
    assert 'rc=1' in out
    assert 'no TensorRT engine is used' in out
    assert not (tmp_path / 'calls').exists()


def test_repair_fails_when_the_engines_check_fails(bash, tmp_path: Path) -> None:
    out = _cli(bash, tmp_path, 'OP_FRAME_ENGINE_EXECUTOR=auto\n', 'cmd_models repair', check_rc=1)
    assert 'rc=1' in out
    assert 'an engine is missing or stale' in out
    assert 'restart frame-engine' not in (tmp_path / 'calls').read_text()


def test_repair_checks_the_engines_before_it_restarts_the_engine(bash, tmp_path: Path) -> None:
    out = _cli(bash, tmp_path, '', 'cmd_models repair')
    assert 'rc=0' in out
    calls = (tmp_path / 'calls').read_text().splitlines()
    assert calls.index(
        'dc run --rm --no-deps -T frame-engine engines check --all --model-dir /models'
    ) < (calls.index('dc restart frame-engine'))


def test_repair_under_rust_checks_nothing(bash, tmp_path: Path) -> None:
    out = _cli(bash, tmp_path, 'OP_FRAME_ENGINE_EXECUTOR=rust\n', 'cmd_models repair', check_rc=1)
    assert 'rc=0' in out
    assert 'engines check' not in (tmp_path / 'calls').read_text()


def test_a_group_of_another_name_does_not_run_the_engines_check(bash, tmp_path: Path) -> None:
    out = _cli(bash, tmp_path, '', 'cmd_models install --only yolo', check_rc=1)
    assert 'rc=0' in out
    assert 'engines check' not in (tmp_path / 'calls').read_text()


@pytest.mark.parametrize('call', ['cmd_models install', 'cmd_models engines'])
def test_a_models_command_makes_the_cache_folders_before_docker_can(
    bash, tmp_path: Path, call: str
) -> None:
    """A folder Docker makes for a mount is owned by root; an update brings mounts an install has no folder for."""
    seen = f'model_setup_run_groups() {{ ls "{tmp_path}/cache" > "{tmp_path}/folders"; }}'
    out = _cli(bash, tmp_path, '', f'{seen}; {call}')
    assert 'rc=0' in out
    folders = (tmp_path / 'folders').read_text().split()
    assert {'prepared', 'engines', 'tensorrt_timing'} <= set(folders)


# ---- the installer -----------------------------------------------------------------------------


def test_the_executor_option_is_in_the_usage(shimmed: Shimmed) -> None:
    assert '--executor auto|rust|tensorrt' in shimmed.run(['--help']).stdout


def test_an_unknown_executor_is_a_usage_error(shimmed: Shimmed) -> None:
    done = dry(shimmed, '--executor', 'trt')
    assert done.returncode == 2
    assert '--executor must be auto, rust or tensorrt' in done.stderr


def test_the_dry_run_plans_the_engine_build_by_default(shimmed: Shimmed) -> None:
    done = dry(shimmed)
    assert done.returncode == 0, done.stderr
    assert 'step engines_build' in done.stdout
    assert 'frame-engine engines needed --all' in done.stdout


def test_executor_rust_plans_no_engine_build(shimmed: Shimmed) -> None:
    done = dry(shimmed, '--executor', 'rust')
    assert done.returncode == 0, done.stderr
    assert 'step engines_build' not in done.stdout
    assert 'build_engines' not in done.stdout
    assert 'step ocr_weights' in done.stdout


def test_the_executor_is_written_to_env(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--executor', 'tensorrt')
    assert done.returncode == 0, done.stderr[-1500:]
    assert env_file(shimmed)['OP_FRAME_ENGINE_EXECUTOR'] == 'tensorrt'


def test_the_first_engine_call_makes_the_folder_it_mounts() -> None:
    """A fresh install reaches the engines step with an empty state volume: the engine's mount of its `projects`
    folder fails unless `volumes-init` has run, so this call must not skip the engine's one dependency."""
    compose = yaml.safe_load((REPO_ROOT / 'docker-compose.yml').read_text(encoding='utf-8'))
    engine = compose['services']['frame-engine']
    assert list(engine['depends_on']) == ['volumes-init']
    assert any(
        isinstance(v, dict) and v.get('volume', {}).get('subpath') for v in engine['volumes']
    )
    setup = MODEL_SETUP.read_text(encoding='utf-8')
    needed = next(ln for ln in setup.splitlines() if ln.startswith('_ms_engines_needed()'))
    assert '--no-deps' not in needed

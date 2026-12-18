"""`openprocessor layout` and `reload`, and how the CLI follows the layout (plan 07 sections 5 and 6.2).

`layout set` refuses while work runs, checks the pair, and then runs this install's own installer with
`--layout`, the one code path that writes the layout's values, stops the services the new layout does not start
and starts the new set. Every docker call is the shim of tests/installer/shims/docker; the installer is a stub
that records its arguments, because its own behaviour is tested in test_layout_option.py.
"""

from __future__ import annotations

import re
import stat
import subprocess
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from installer_harness import REPO_ROOT
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst


def _install_layout(inst: Path, layout: str | None, footprint: str = 'standard') -> None:
    lines = [
        ln
        for ln in (inst / '.env').read_text().splitlines()
        if not ln.startswith(('OP_LAYOUT=', 'OP_FOOTPRINT='))
    ]
    lines.append(f'OP_FOOTPRINT={footprint}')
    if layout:
        lines.append(f'OP_LAYOUT={layout}')
    (inst / '.env').write_text('\n'.join(lines) + '\n')
    (inst / 'deploy/compose/docker-compose.home.yml').write_text('services: {}\n')


def _stub_setup(inst: Path) -> Path:
    """The installer the CLI re-runs: it only records how it was called."""
    out = inst / 'setup.args'
    stub = inst / 'setup-openprocessor.sh'
    stub.write_text(f'#!/bin/bash\necho "$@" > "{out}"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return out


def _run(shimmed: Shimmed, inst: Path, *args: str, **env: str):
    return cli(shimmed, inst, *args, OP_LAYOUT='', OP_FOOTPRINT='', **env)


def test_layout_show_names_the_layout_and_how_to_change_it(shimmed: Shimmed, inst: Path) -> None:
    _install_layout(inst, 'home', 'small')
    done = _run(shimmed, inst, 'layout')
    assert done.returncode == 0, done.stderr
    assert (
        'LAYOUT home: 8 containers (api runs front, api-py, worker, worker-fast, beat)'
        in done.stdout
    )
    assert 'layout set home|scale' in done.stdout


def test_an_install_without_a_recorded_layout_keeps_the_shape_of_its_footprint(
    shimmed: Shimmed, inst: Path
) -> None:
    _install_layout(inst, None, 'tiny')
    assert 'LAYOUT home' in _run(shimmed, inst, 'layout', 'show').stdout
    _install_layout(inst, None, 'standard')
    assert 'LAYOUT scale' in _run(shimmed, inst, 'layout', 'show').stdout


def test_config_show_prints_the_layout_line(shimmed: Shimmed, inst: Path) -> None:
    _install_layout(inst, 'scale')
    assert 'LAYOUT scale' in _run(shimmed, inst, 'config', 'show').stdout


@pytest.mark.parametrize(
    'args',
    [[], ['split'], ['home', '--nope'], ['home', '--timeout'], ['home', '--timeout', 'soon']],
)
def test_layout_set_refuses_a_bad_command_line_with_the_usage_code(
    shimmed: Shimmed, inst: Path, args: list[str]
) -> None:
    _install_layout(inst, 'scale')
    setup = _stub_setup(inst)
    done = _run(shimmed, inst, 'layout', 'set', *args)
    assert done.returncode == 2, done.stdout + done.stderr
    assert not setup.exists()


def test_scale_is_refused_below_the_standard_footprint(shimmed: Shimmed, inst: Path) -> None:
    _install_layout(inst, 'home', 'small')
    setup = _stub_setup(inst)
    done = _run(shimmed, inst, 'layout', 'set', 'scale')
    assert done.returncode == 2
    assert 'needs the standard footprint' in done.stderr + done.stdout
    assert not setup.exists()


def test_the_layout_it_already_has_is_not_changed(shimmed: Shimmed, inst: Path) -> None:
    _install_layout(inst, 'home')
    setup = _stub_setup(inst)
    done = _run(shimmed, inst, 'layout', 'set', 'home')
    assert done.returncode == 0
    assert 'already runs the home layout' in done.stdout + done.stderr
    assert not setup.exists()


def test_a_gpu_claim_refuses_the_change(shimmed: Shimmed, inst: Path) -> None:
    _install_layout(inst, 'scale')
    shimmed.flag('training_lock')
    setup = _stub_setup(inst)
    done = _run(shimmed, inst, 'layout', 'set', 'home')
    assert done.returncode == 1
    assert 'holds the GPUs' in done.stderr + done.stdout
    assert not setup.exists()


def test_running_jobs_refuse_the_change_unless_it_waits(shimmed: Shimmed, inst: Path) -> None:
    _install_layout(inst, 'scale')
    shimmed.flag('postgres_container')
    shimmed.flag('jobs_running', '3\n')
    setup = _stub_setup(inst)
    refused = _run(shimmed, inst, 'layout', 'set', 'home')
    assert refused.returncode == 1
    assert '3 job(s) are running' in refused.stderr + refused.stdout
    assert 'pass --wait' in refused.stderr + refused.stdout
    assert not setup.exists()
    # --wait is bounded by --timeout: with nothing finishing it gives up and changes nothing
    waited = _run(shimmed, inst, 'layout', 'set', 'home', '--wait', '--timeout', '0')
    assert waited.returncode == 1
    assert 'still running after 0 s' in waited.stderr + waited.stdout
    assert not setup.exists()


def test_no_running_job_hands_the_change_to_the_installer(shimmed: Shimmed, inst: Path) -> None:
    _install_layout(inst, 'scale')
    shimmed.flag('postgres_container')
    shimmed.flag('jobs_running', '0\n')
    setup = _stub_setup(inst)
    done = _run(shimmed, inst, 'layout', 'set', 'home')
    assert done.returncode == 0, done.stderr
    assert re.fullmatch(r'--dir \S+ --layout home\n', setup.read_text())


def test_a_stack_that_is_down_holds_no_job(shimmed: Shimmed, inst: Path) -> None:
    """No postgres container, so no work to lose: the installer runs."""
    _install_layout(inst, 'home')
    setup = _stub_setup(inst)
    done = _run(shimmed, inst, 'layout', 'set', 'scale')
    assert done.returncode == 0, done.stderr
    assert '--layout scale' in setup.read_text()


def test_the_job_count_is_read_in_the_deployment_scope_the_row_level_policies_need(
    shimmed: Shimmed, inst: Path
) -> None:
    _install_layout(inst, 'scale')
    shimmed.flag('postgres_container')
    _stub_setup(inst)
    _run(shimmed, inst, 'layout', 'set', 'home')
    queries = [ln for ln in shimmed.log_lines('docker compose') if 'FROM jobs' in ln]
    assert queries
    assert "set_config('op.scope', 'deployment', true)" in queries[0]


# --- reload and restart ------------------------------------------------------------------------------


def test_reload_restarts_one_member_inside_the_combined_container(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    done = _run(shimmed, inst, 'reload', 'worker')
    assert done.returncode == 0, done.stderr
    calls = shimmed.log_lines('docker compose')
    assert any(ln.endswith(' exec -T api /command/s6-svc -r /run/service/worker') for ln in calls)


def test_reload_refuses_a_name_that_is_not_a_member(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    done = _run(shimmed, inst, 'reload', 'cropwright')
    assert done.returncode == 2
    assert 'is not a member of the combined api container' in done.stderr + done.stdout
    assert not [ln for ln in shimmed.log_lines('docker compose') if 's6-svc' in ln]


def test_reload_needs_a_name(shimmed: Shimmed, inst: Path) -> None:
    assert _run(shimmed, inst, 'reload').returncode == 2


def test_on_scale_a_reload_is_the_restart_of_that_service(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'scale')
    done = _run(shimmed, inst, 'reload', 'api-py')
    assert done.returncode == 0, done.stderr
    assert any(ln.endswith(' restart api-py') for ln in shimmed.log_lines('docker compose'))


@pytest.mark.parametrize('name', ['api-py', 'worker', 'jobs-beat', 'jobs-worker', 'curation-vlm'])
def test_restarting_a_member_on_home_recreates_the_combined_container(
    shimmed: Shimmed, inst: Path, name: str
) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    shimmed.flag('services', 'api\npostgres\n')
    # the split services the layout profiles keep out of the file list (`jobs-beat` is one, not an s6 member name)
    shimmed.flag('services_layout_profiles', 'api-py\njobs-beat\njobs-worker\n')
    done = _run(shimmed, inst, 'restart', name)
    assert done.returncode == 0, done.stderr
    assert 'recreating api' in done.stdout + done.stderr
    ups = [ln for ln in shimmed.mutating_docker_calls() if ' up -d ' in ln]
    assert ups
    assert ups[-1].endswith(' up -d --force-recreate --no-deps api')


def test_restarting_a_service_on_scale_is_unchanged(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'scale')
    done = _run(shimmed, inst, 'restart', 'api-py')
    assert done.returncode == 0, done.stderr
    assert shimmed.mutating_docker_calls()[-1].endswith(' up -d --force-recreate --no-deps api-py')


# --- one-off jobs and the curation commands ---------------------------------------------------------


def test_a_one_off_job_on_home_runs_in_the_combined_image_without_its_supervisor(
    shimmed: Shimmed, inst: Path
) -> None:
    """`docker compose run` with /init as the entrypoint would start a second front, workers and beat."""
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    done = _run(shimmed, inst, 'user', 'list')
    assert done.returncode == 0, done.stderr
    run = next(ln for ln in shimmed.log_lines('docker compose') if ' run ' in ln)
    assert run.endswith(
        ' run --rm --no-deps -T -w /app --entrypoint  api python -m scripts.admin.users list'
    )


def test_a_one_off_job_on_scale_runs_in_the_python_api_service(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'scale')
    assert _run(shimmed, inst, 'user', 'list').returncode == 0
    run = next(ln for ln in shimmed.log_lines('docker compose') if ' run ' in ln)
    assert run.endswith(' run --rm --no-deps -T -w /app api-py python -m scripts.admin.users list')


@pytest.mark.parametrize('sub', ['up', 'down', 'logs', 'status'])
def test_the_curation_commands_on_home_say_the_workers_are_members_and_touch_nothing(
    shimmed: Shimmed, inst: Path, sub: str
) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    done = _run(shimmed, inst, 'curation', sub)
    assert done.returncode == 0, done.stderr
    assert 'run inside the api container' in done.stdout + done.stderr
    assert shimmed.mutating_docker_calls() == []
    assert not [ln for ln in shimmed.log_lines('docker compose') if 'curation' in ln]


def test_the_evaluator_named_on_home_is_started_as_the_service_of_its_own_profile(
    shimmed: Shimmed, inst: Path
) -> None:
    """The bake-off evaluator is no member of the combined container: nothing else reads its queue, so
    `curation up curation-evaluator` (the documented way to start it) must start it on home as well."""
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    done = _run(shimmed, inst, 'curation', 'up', 'curation-evaluator')
    assert done.returncode == 0, done.stderr
    ups = [ln for ln in shimmed.mutating_docker_calls() if ' up -d' in ln]
    assert len(ups) == 1, shimmed.mutating_docker_calls()
    assert ups[0].endswith(' --profile evaluator up -d curation-evaluator')


def test_the_evaluator_named_on_home_is_stopped_alone(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    done = _run(shimmed, inst, 'curation', 'down', 'curation-evaluator')
    assert done.returncode == 0, done.stderr
    calls = shimmed.mutating_docker_calls()
    assert len(calls) == 1, calls
    assert calls[0].endswith(' --profile evaluator rm --stop --force curation-evaluator')


def test_a_member_named_on_home_still_starts_no_service(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('allow_mutations')
    _install_layout(inst, 'home')
    done = _run(shimmed, inst, 'curation', 'up', 'curation-vlm-worker', 'curation-evaluator')
    assert done.returncode == 0, done.stderr
    assert 'run inside the api container' in done.stdout + done.stderr
    assert shimmed.mutating_docker_calls() == []


def test_status_on_home_lists_the_combined_api_and_asks_it_for_its_members(
    shimmed: Shimmed, inst: Path
) -> None:
    _install_layout(inst, 'home')
    shimmed.flag('services', 'frame-engine\napi\npostgres\nvalkey\ndb-migrate\n')
    shimmed.flag('compose_ps', 'api|running|healthy|0\nframe-engine|running|healthy|0\n')
    done = _run(shimmed, inst, 'status')
    out = re.sub(r'\x1b\[[0-9;]*m', '', done.stdout)
    assert re.search(r'^\s*api:\s+healthy', out, re.M)
    assert 'Members of api:' in out
    assert any(
        'exec -T api python /app/scripts/healthcheck/app_healthcheck.py --members' in ln
        for ln in shimmed.log_lines('docker compose')
    )


def test_the_reload_names_are_the_s6_members_of_the_image() -> None:
    """`reload MEMBER` addresses /run/service/<member>: the names are the folders of docker/app/s6-rc.d, less the
    one-shot settings check."""
    members = (
        subprocess.run(
            [
                'bash',
                '-c',
                f'source "{REPO_ROOT}/scripts/lib/compose_files.sh"; echo "${{COMPOSE_HOME_MEMBERS[*]}}"',
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        .stdout.strip()
        .split()
    )
    image = {p.name for p in (REPO_ROOT / 'docker/app/s6-rc.d').iterdir() if p.is_dir()}
    assert set(members) == image - {'settings-check'}

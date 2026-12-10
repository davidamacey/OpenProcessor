"""compose_stop_inactive: an upgrade or a layout change must not leave the old containers running.

``docker compose up -d --remove-orphans`` removes the containers of services that no file defines any more
(``worker``, ``worker-fast`` once the home overlay stops defining them) and does not stop a running service whose
profile became inactive (``api-py``, ``jobs-beat`` and the curation workers move into the profile ``split-app``
on the home layout). So two containers would answer the DNS name ``api-py``, and the old beat would hold the beat
lock. ``compose_stop_inactive`` (scripts/lib/compose_files.sh) stops and removes the second kind first.

Docs: https://docs.docker.com/reference/cli/docker/compose/up/ (``--remove-orphans``: containers for services
not defined in the Compose file), https://docs.docker.com/compose/how-tos/profiles/ (a service is started only
with an active profile; naming it on a command line activates its profile),
https://docs.docker.com/reference/cli/docker/compose/config/ (``--services``),
https://docs.docker.com/reference/cli/docker/container/ls/ (``--format`` with ``.Label``).
Every docker call here is the shim of tests/installer/shims/docker.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

from installer_harness import PROJECT, REPO_ROOT


if TYPE_CHECKING:
    from installer_harness import Shimmed

LIB = REPO_ROOT / 'scripts' / 'lib' / 'compose_files.sh'

# What a v0.7.0 tiny install with the curation tier runs: the split-home set, with the Python API as its own service.
V070_HOME = (
    'api',
    'api-py',
    'worker',
    'worker-fast',
    'jobs-beat',
    'curation-detection-worker',
    'curation-vlm-worker',
    'backup-verify-db',
    'postgres',
    'valkey',
    'frame-engine',
    'flower',
)
# The services of the v0.8.0 home file list: `api` is the combined container.
HOME_ACTIVE = ('api', 'backup-worker', 'backup-verify-db', 'postgres', 'valkey', 'frame-engine')
# What the home overlay moves into the layout profiles.
HOME_LAYOUT_PROFILES = (
    'api-py',
    'jobs-beat',
    'curation-detection-worker',
    'curation-vlm-worker',
    'jobs-worker',
    'interactive-worker',
    'periodic-worker',
)


def _run_stop_inactive(
    shimmed: Shimmed,
    running: tuple[str, ...],
    active: tuple[str, ...],
    layout_profiles: tuple[str, ...],
) -> list[str]:
    """The state-changing compose calls compose_stop_inactive makes for these running and defined services."""
    shimmed.flag('allow_mutations')
    shimmed.flag('services', '\n'.join(active) + '\n')
    shimmed.flag('services_layout_profiles', '\n'.join(layout_profiles) + '\n')
    shimmed.state.joinpath('containers.tsv').write_text(
        ''.join(f'{PROJECT}|/srv/inst|{PROJECT}-{svc}-1||{svc}\n' for svc in running)
    )
    script = (
        f'source "{LIB}"; OP_PROJECT={PROJECT}; '
        'dc() { docker compose -p "$OP_PROJECT" "$@"; }; '
        'log_info() { echo "$*" >&2; }; '
        'compose_stop_inactive /srv/inst'
    )
    done = subprocess.run(
        ['bash', '-c', script],
        check=False,
        env=shimmed.env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return [
        re.sub(rf'^docker compose -p {PROJECT} ', '', ln) for ln in shimmed.mutating_docker_calls()
    ]


def test_the_split_services_of_a_v070_home_install_are_stopped_and_removed(
    shimmed: Shimmed,
) -> None:
    calls = _run_stop_inactive(shimmed, V070_HOME, HOME_ACTIVE, HOME_LAYOUT_PROFILES)
    gone = ['api-py', 'jobs-beat', 'curation-detection-worker', 'curation-vlm-worker']
    assert calls == [f'stop {" ".join(gone)}', f'rm -f {" ".join(gone)}']


def test_the_v070_home_set_is_covered_by_the_profile_difference_plus_orphan_removal(
    shimmed: Shimmed,
) -> None:
    """api-py and jobs-beat (and the curation workers) come from the profile difference; `worker` and
    `worker-fast` are defined by no file of the new list, so `up --remove-orphans` removes them."""
    calls = _run_stop_inactive(shimmed, V070_HOME, HOME_ACTIVE, HOME_LAYOUT_PROFILES)
    named = {svc for call in calls for svc in call.split()[1:] if not svc.startswith('-')}
    defined = set(HOME_ACTIVE) | set(HOME_LAYOUT_PROFILES)
    orphans = (
        set(V070_HOME) - defined - {'flower'}
    )  # flower is an opt-in profile service, never touched
    assert orphans == {'worker', 'worker-fast'}
    assert not named & orphans
    assert set(V070_HOME) - {'flower'} <= named | set(HOME_ACTIVE) | orphans


def test_moving_from_scale_to_home_stops_the_one_queue_workers(shimmed: Shimmed) -> None:
    scale_running = (
        'api',
        'api-py',
        'jobs-worker',
        'interactive-worker',
        'periodic-worker',
        'jobs-beat',
    )
    calls = _run_stop_inactive(shimmed, scale_running, HOME_ACTIVE, HOME_LAYOUT_PROFILES)
    gone = ['api-py', 'jobs-beat', 'jobs-worker', 'interactive-worker', 'periodic-worker']
    assert len(calls) == 2
    assert set(calls[0].split()[1:]) == set(gone)
    assert calls[1].startswith('rm -f ')
    assert set(calls[1].split()[2:]) == set(gone)


def test_moving_from_home_to_scale_has_nothing_to_stop_but_the_orphans(shimmed: Shimmed) -> None:
    """On scale no file puts a service into a layout profile, so the difference is empty; the old home
    `worker` and `worker-fast` are orphans of the scale file list."""
    scale_active = (
        'api',
        'api-py',
        'jobs-worker',
        'backup-worker',
        'jobs-beat',
        'postgres',
        'valkey',
    )
    calls = _run_stop_inactive(
        shimmed, ('api', 'worker', 'worker-fast', 'backup-worker', 'postgres'), scale_active, ()
    )
    assert calls == []


def test_a_service_of_an_opt_in_profile_is_never_touched(shimmed: Shimmed) -> None:
    calls = _run_stop_inactive(
        shimmed,
        ('api', 'flower', 'segmenter', 'curation-evaluator'),
        HOME_ACTIVE,
        HOME_LAYOUT_PROFILES,
    )
    assert calls == []


def test_nothing_running_means_no_compose_stop_at_all(shimmed: Shimmed) -> None:
    assert _run_stop_inactive(shimmed, (), HOME_ACTIVE, HOME_LAYOUT_PROFILES) == []


def test_every_start_that_removes_orphans_is_preceded_by_the_stop(shimmed: Shimmed) -> None:
    """`up -d --remove-orphans` is the start of the installer (three sites), of `./openprocessor start` and of the
    checkout setup; each runs compose_stop_inactive on the line(s) before it."""
    sites = 0
    for path in ('setup-openprocessor.sh', 'openprocessor', 'scripts/lib/setup_services.sh'):
        lines = (REPO_ROOT / path).read_text().splitlines()
        for i, line in enumerate(lines):
            if re.search(r'\bdc up -d\b', line) and '--remove-orphans' in line:
                sites += 1
                before = [ln for ln in lines[max(0, i - 4) : i] if not ln.strip().startswith('#')]
                assert any('compose_stop_inactive' in ln for ln in before), (path, i + 1, line)
    assert sites == 5

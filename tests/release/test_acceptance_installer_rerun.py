"""``installer_rerun`` of acceptance_run.sh: a re-run of the installer on a settled install recreates nothing.

An install is not settled when its env files changed since its last ``up``: the upgrade puts the converted
detectors back into ``OP_MODEL_PRELOAD``, and ``vlm use`` rewrites the ``VLM_*`` values. Compose then
recreates every service that loads those files at the next ``up -d``, whoever runs it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.release.test_acceptance_run import _happy_routes, by_name, run


if TYPE_CHECKING:
    from pathlib import Path


def _install(tmp_path: Path, on_upgrade: str) -> tuple[Path, Path, Path]:
    """An install whose next ``up -d`` (``start`` or ``upgrade``) recreates its containers."""
    inst, bindir, calls = tmp_path / 'inst', tmp_path / 'bin', tmp_path / 'calls'
    inst.mkdir()
    bindir.mkdir()
    stale, ids = tmp_path / 'stale', tmp_path / 'ids'
    stale.touch()
    ids.write_text('aaa\n')
    cli = inst / 'openprocessor'
    cli.write_text(
        f'#!/bin/bash\necho "$*" >> {calls}\n'
        f'if [[ -e {stale} ]]; then echo "$1-id" > {ids}; rm {stale}; fi\n'
        f'[[ $1 != upgrade ]] || {{ {on_upgrade}; }} >> {ids}\n'
    )
    cli.chmod(0o755)
    docker = bindir / 'docker'
    docker.write_text(f'#!/bin/bash\n[[ $1 != ps ]] || cat {ids}\n')
    docker.chmod(0o755)
    return inst, bindir, calls


def _rerun(fake, tmp_path: Path, on_upgrade: str = 'true') -> tuple[dict, list[str]]:
    inst, bindir, calls = _install(tmp_path, on_upgrade)
    polls = [0]

    def ready(_payload: str):
        polls[0] += 1
        if polls[0] < 3:
            return 503, {'status': 'loading'}
        with calls.open('a') as log:
            log.write('ready\n')
        return 200, {'status': 'ready'}

    routes = _happy_routes()
    routes[('GET', '/ready')] = (200, ready)
    _proc, data = run(
        fake(routes), tmp_path, '--only', 'installer_rerun', '--install-dir', str(inst),
        '--project-name', 'op-acc', path_prefix=f'{bindir}:',
    )  # fmt: skip
    return by_name(data)['installer_rerun'], calls.read_text().splitlines()


def test_the_install_is_started_and_ready_before_the_containers_are_counted(
    fake, tmp_path: Path
) -> None:
    phase, calls = _rerun(fake, tmp_path)
    assert phase['status'] == 'pass', phase
    assert calls == ['start', 'ready', 'upgrade --yes']


def test_a_rerun_that_recreates_a_container_still_fails(fake, tmp_path: Path) -> None:
    phase, _calls = _rerun(fake, tmp_path, on_upgrade='echo bbb')
    assert phase['status'] == 'fail', phase
    assert 'recreated containers' in phase['message']

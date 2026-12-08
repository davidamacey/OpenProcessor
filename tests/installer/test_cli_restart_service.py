"""`./openprocessor restart <service>` applies the install's current compose configuration.

`docker compose restart` stops and starts the existing container, so a changed `.env` key or mount is
not applied (https://docs.docker.com/reference/cli/docker/compose/restart/: "If you make changes to your
compose.yml configuration, these changes are not reflected after running this command"). Recreating the
one service (`up -d --force-recreate --no-deps`) reads the configuration again and leaves its
dependencies alone (https://docs.docker.com/reference/cli/docker/compose/up/).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import test_cli_project
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst


def test_restart_of_a_service_recreates_it_from_the_current_configuration(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('allow_mutations')
    result = cli(shimmed, inst, 'restart', 'api')
    assert result.returncode == 0, result.stderr
    calls = shimmed.mutating_docker_calls()
    assert [ln for ln in calls if ln.endswith(' up -d --force-recreate --no-deps api')], calls
    assert not [ln for ln in calls if ' restart ' in ln], calls
    recreate = next(ln for ln in calls if ' --force-recreate ' in ln)
    assert f' -f {inst}/docker-compose.yml' in recreate

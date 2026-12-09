"""`./openprocessor status` probes the services and ports of THIS install (#363)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import test_cli_project
from test_cli_project import cli


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst


def _plain(text: str) -> str:
    return re.sub(r'\x1b\[[0-9;]*m', '', text)


def _probed_urls(shimmed: Shimmed) -> list[str]:
    return [ln for ln in shimmed.log.read_text().splitlines() if ln.startswith('curl ')]


def test_a_refused_probe_prints_one_http_code_not_two(shimmed: Shimmed, inst: Path) -> None:
    shimmed.flag('health_down')
    done = cli(shimmed, inst, 'status')
    assert done.returncode == 0, done.stderr
    assert 'HTTP 000)' in done.stdout
    assert '000000' not in done.stdout


def test_status_probes_the_ports_in_this_installs_env(shimmed: Shimmed, inst: Path) -> None:
    with (inst / '.env').open('a') as env:
        env.write('API_PORT=5703\nFRAME_ENGINE_METRICS_PORT=5713\n')
    done = cli(shimmed, inst, 'status')
    assert done.returncode == 0, done.stderr
    urls = ' '.join(_probed_urls(shimmed))
    assert 'localhost:5713/' in urls
    assert 'localhost:5703/' in urls
    assert 'localhost:4613' not in urls
    assert 'Frame engine (5713)' in done.stdout


def test_a_service_outside_the_installed_tiers_is_not_probed(shimmed: Shimmed, inst: Path) -> None:
    # compose lists only the services of the active profiles and overlays; a
    # core install has no Grafana
    shimmed.flag('services', 'postgres\napi\n')
    done = cli(shimmed, inst, 'status')
    assert done.returncode == 0, done.stderr
    urls = ' '.join(_probed_urls(shimmed))
    assert ':4613' not in urls
    assert ':4605' not in urls
    out = _plain(done.stdout)
    assert 'Frame engine (4613): not part of this install' in out
    assert 'Grafana (4605):   not part of this install' in out
    assert 'API (4603):       healthy' in out
    assert re.search(r'library-render:\s+not part of this install', out)


def test_the_render_worker_is_listed_when_its_tier_is_installed(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.flag('services', 'postgres\napi\nlibrary-render\n')
    done = cli(shimmed, inst, 'status')
    assert done.returncode == 0, done.stderr
    out = _plain(done.stdout)
    assert not re.search(r'library-render:\s+not part of this install', out)
    assert re.search(r'library-render:\s+not created', out)

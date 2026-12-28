"""The ports a harness publishes and the inputs the example file names (audit 28 Dec 2026, P5): the scaled harness's
fixed ports were not in the port preflight, and one input a tier needs was in no example."""

from __future__ import annotations

import re
import tomllib

import pytest

from tests.scripts.test_round_real import REPO, Round, rnd


__all__ = ['rnd']  # the fixture, used by name
# the round sets neither VERIFY_REPLICA*_PORT, so the defaults of the overlay are what it publishes
SCALE_PORTS = re.findall(
    r'\$\{VERIFY_REPLICA\d_PORT:-(\d+)\}:',
    (REPO / 'docker' / 'test' / 'compose.scale.yml').read_text(),
)


def test_the_scaled_harness_publishes_fixed_ports() -> None:
    assert SCALE_PORTS == ['14725', '14726']


@pytest.mark.timeout(900)
@pytest.mark.parametrize('port', SCALE_PORTS)
def test_a_held_scale_port_is_refused_before_the_live_stack_starts(rnd: Round, port: str) -> None:
    done = rnd.run('--preflight', '--only', 'py-live', FAKE_BUSY_PORTS=port)
    assert done.returncode == 3, done.stdout + done.stderr
    assert f'port {port} (op-r3-live) is held' in done.stderr


def test_the_example_inputs_file_names_every_input_a_tier_needs() -> None:
    section, named = '', set()
    for line in (REPO / 'scripts' / 'test' / 'test_inputs.env.example').read_text().splitlines():
        if header := re.fullmatch(r'\[([a-z0-9_]+)\]', line.strip()):
            section = f'{header[1]}.'
        elif value := re.match(r'([A-Za-z_]\w*)=', line):
            named.add(section + value[1])
    tiers = tomllib.loads((REPO / 'scripts' / 'test' / 'tiers.toml').read_text())['tier']
    needed = {n.removeprefix('input:') for t in tiers for n in t['needs'] if n.startswith('input:')}
    assert needed - named == set()

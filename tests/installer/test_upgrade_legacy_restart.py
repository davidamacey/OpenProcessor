"""An upgrade that converts a 0.7.0 detector restarts every service that reads the start list.

The converted detector goes back into ``OP_MODEL_PRELOAD`` in ``.env`` after the stack is already up. Every app
service reads that file (``env_file``), not only the engine, so the installer brings the stack up again the way
it started it: with the same arguments, and so without a service it left out at the first start.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from installer_harness import add_release, install


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LICENCE = '--accept-deepstream-licence'


def _ups(shimmed: Shimmed) -> tuple[list[str], list[str]]:
    """The arguments of each ``compose up`` of the stack before and after the conversion."""
    before: list[str] = []
    after: list[str] = []
    seen = before
    for line in shimmed.log.read_text().splitlines():
        if '/app/export/convert_legacy.py' in line:
            seen = after
        elif line.startswith('docker compose ') and ' up -d --remove-orphans' in line:
            seen.append('up -d --remove-orphans' + line.split(' up -d --remove-orphans', 1)[1])
        elif line.startswith('docker compose ') and ' up -d --no-deps frame-engine' in line:
            seen.append('up -d --no-deps frame-engine')
    return before, after


@pytest.mark.parametrize(
    ('tiers', 'args'),
    [('core', ()), ('core', ('--skip-models',)), ('core,video', ('--skip-models', LICENCE))],
    ids=['models', 'no-models', 'video-engine-left-out'],
)
def test_the_stack_comes_up_again_as_it_started(
    shimmed: Shimmed, tmp_path: Path, tiers: str, args: tuple[str, ...]
) -> None:
    add_release(shimmed, tmp_path, 'v9.9.10')
    assert install(shimmed, *args, tiers=tiers).returncode == 0
    inst = shimmed.root / 'inst'
    engine_file = inst / 'models' / 'car' / '1' / 'model.plan'
    engine_file.parent.mkdir(parents=True)
    engine_file.write_bytes(b'x')
    with (inst / '.env').open('a') as env:
        env.write('OP_MODEL_PRELOAD=car\n')
    shimmed.flag('convert_legacy_out', 'converted\tcar\t1\n')
    shimmed.log.write_text('')

    done = install(shimmed, *args, '--version', 'v9.9.10', '--yes', tiers=tiers)

    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert 'OP_MODEL_PRELOAD=car' in (inst / '.env').read_text().splitlines()
    before, after = _ups(shimmed)
    assert before, 'the upgrade started the stack'
    assert after == [before[-1]]

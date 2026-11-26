"""The installer writes the closed tier list to `.env` as OP_TIERS, an output the API reads.

The installer's own input of the same name (`--tiers`, the OP_TIERS environment variable) is never
read from `.env`: a re-run takes the tiers from `--tiers` or from its recorded state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, env_file


if TYPE_CHECKING:
    from installer_harness import Shimmed


@pytest.mark.parametrize(
    ('tiers', 'written'),
    [
        ('core,cropwright,render', 'core,cropwright,render'),
        (
            'core,curation,vlm,trainer,cropwright,render',
            'core,curation,vlm,trainer,cropwright,render',
        ),
        ('vlm', 'core,curation,vlm'),
    ],
)
def test_the_closed_list_is_written(shimmed: Shimmed, tiers: str, written: str) -> None:
    done = configure(shimmed, tiers=tiers)
    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['OP_TIERS'] == written


def test_a_widening_rerun_rewrites_it(shimmed: Shimmed) -> None:
    assert configure(shimmed, tiers='core,cropwright,render').returncode == 0
    assert env_file(shimmed)['OP_TIERS'] == 'core,cropwright,render'
    wider = configure(shimmed, tiers='core,curation,vlm,trainer,cropwright,render')
    assert wider.returncode == 0, wider.stderr
    assert env_file(shimmed)['OP_TIERS'] == 'core,curation,vlm,trainer,cropwright,render'


def test_a_rerun_without_tiers_keeps_it(shimmed: Shimmed) -> None:
    assert configure(shimmed, tiers='core,cropwright,render').returncode == 0
    again = shimmed.run(
        ['--unattended', '--no-start', '--dir', 'inst'],
        OP_HEALTH_TIMEOUT='1',
    )
    assert again.returncode == 0, again.stderr[-1500:]
    assert env_file(shimmed)['OP_TIERS'] == 'core,cropwright,render'


def test_the_env_value_does_not_steer_what_a_rerun_selects(shimmed: Shimmed) -> None:
    assert configure(shimmed, tiers='core,cropwright,render').returncode == 0
    env_path = shimmed.root / 'inst' / '.env'
    env_path.write_text(
        env_path.read_text() + '\nOP_TIERS=core,curation,vlm,trainer,cropwright,render\n'
    )
    again = shimmed.run(
        ['--unattended', '--no-start', '--dir', 'inst'],
        OP_HEALTH_TIMEOUT='1',
    )
    assert again.returncode == 0, again.stderr[-1500:]
    assert env_file(shimmed)['OP_TIERS'] == 'core,cropwright,render'

"""The port block of the 0.7.0 install (``pf_install_bases``, round_preflight.sh).

The saved 0.7.0 snapshot is keyed by the block it was installed on, so a round that picks another block does not
find it and installs 0.7.0 again (up to three hours). With a snapshot the preflight takes its block, and fails,
naming who holds a port, when that block is taken.
"""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_sh import REPO


if TYPE_CHECKING:
    from pathlib import Path


def _snapshot(store: Path, port_base: int) -> Path:
    """A saved snapshot as v070_save leaves it: the install folder in a tar, its state naming its ports."""
    folder = store / ('a' * 64)
    folder.mkdir(parents=True)
    state = (
        f'{{"version": "v0.7.0", "ports": "API_PORT={port_base + 3},GRAFANA_PORT={port_base + 5}"}}'
    )
    with tarfile.open(folder / 'install.tar', 'w') as tar:
        member = tarfile.TarInfo('./.install/state.json')
        member.size = len(state)
        tar.addfile(member, io.BytesIO(state.encode()))
    (folder / 'complete').touch()
    return folder


def _bases(tmp_path: Path, store: Path, *held: int) -> subprocess.CompletedProcess[str]:
    script = (
        'ROOT=$PWD; source scripts/test/lib/round_preflight.sh; PREFLIGHT_FAILS=0;'
        f' OUT={tmp_path / "out"};'
        ' pf_needed() { return 0; }; pf_tier_selected_any() { return 0; };'
        f' input_value() {{ [[ $1 != OP_R3_V070_SNAPSHOT ]] || echo {store}; }};'
        f' pf_port_free() {{ [[ " {" ".join(map(str, held))} " != *" $1 "* ]]; }};'
        ' pf_holder() { echo "holder-of-$1"; };'
        ' INST_BASE=; V070_BASE=; SMALL_BASE=; pf_install_bases;'
        ' echo "$INST_BASE $V070_BASE $SMALL_BASE $PREFLIGHT_FAILS"'
    )
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ},
        cwd=REPO,
    )


@pytest.mark.parametrize(
    ('saved', 'bases'),
    [(5100, '4700 5100 4900 0'), (4700, '4900 4700 5100 0')],
    ids=['a-later-block', 'the-first-block'],
)
def test_the_block_of_the_saved_snapshot_is_the_0_7_0_installs(
    tmp_path: Path, saved: int, bases: str
) -> None:
    _snapshot(tmp_path / 'store', saved)
    done = _bases(tmp_path, tmp_path / 'store')
    assert done.stdout.strip() == bases, done.stderr


@pytest.mark.parametrize('port', [4913, 5484], ids=['in-the-block', 'cropwright'])
def test_a_held_port_of_the_snapshot_block_fails_naming_its_holder(
    tmp_path: Path, port: int
) -> None:
    _snapshot(tmp_path / 'store', 4900)
    done = _bases(tmp_path, tmp_path / 'store', port)
    assert done.stdout.split()[-1] == '1', done.stdout + done.stderr
    assert f'port {port} is held by holder-of-{port}' in done.stderr
    assert '0.7.0 snapshot' in done.stderr


def test_without_a_snapshot_a_held_block_is_passed_over(tmp_path: Path) -> None:
    (tmp_path / 'store').mkdir()
    done = _bases(tmp_path, tmp_path / 'store', 4913)
    assert done.stdout.strip() == '4700 5100 5300 0', done.stderr


def test_a_snapshot_whose_block_cannot_be_read_fails(tmp_path: Path) -> None:
    (_snapshot(tmp_path / 'store', 4900) / 'install.tar').write_bytes(b'not a tar')
    done = _bases(tmp_path, tmp_path / 'store')
    assert done.stdout.split()[-1] == '1', done.stdout + done.stderr
    assert 'cannot be read' in done.stderr

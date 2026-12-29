"""The round's preflight and the input folders a chosen tier reads: tier native-parity-real says what it reads, and a
broken link under an input folder refuses the round at its start (audit 28 Dec 2026, C1: seven weights were dangling
links, and seven rows of the tier would have failed hours in)."""

from __future__ import annotations

import tomllib
from typing import TYPE_CHECKING

import pytest

from scripts.native_parity import run_real
from tests.scripts.test_round_real import REPO, Round, rnd


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ['rnd']  # the fixture, used by name
pytestmark = pytest.mark.timeout(900)
PARITY = sorted(run_real.HOST_INPUTS)


def _needs(tier: str) -> list[str]:
    table = tomllib.loads((REPO / 'scripts' / 'test' / 'tiers.toml').read_text())
    return next(t for t in table['tier'] if t['name'] == tier)['needs']


def test_native_parity_real_declares_every_input_its_runner_reads() -> None:
    declared = sorted(n for n in _needs('native-parity-real') if n.startswith('input:'))
    assert declared == [f'input:{run_real.HOST_SECTION}.{name}' for name in PARITY]


def _parity_inputs(rnd: Round, folder: Path, omit: str = '') -> None:
    lines = [f'[{run_real.HOST_SECTION}]']
    for name in PARITY:
        (folder / name).mkdir(parents=True, exist_ok=True)
        if name != omit:
            lines.append(f'{name}={folder / name}')
    rnd.inputs.write_text('OP_SOMETHING=1\n' + '\n'.join(lines) + '\n')


def test_a_broken_link_under_an_input_folder_is_refused_with_link_and_tier(
    rnd: Round, tmp_path: Path
) -> None:
    _parity_inputs(rnd, tmp_path / 'in')
    nested = tmp_path / 'in' / 'OP_PARITY_MODELS' / 'pose' / '1'
    nested.mkdir(parents=True)
    (nested / 'model.json').symlink_to(tmp_path / 'removed' / 'model.json')
    done = rnd.run('--preflight', '--only', 'native-parity-real')
    assert done.returncode == 3, done.stdout + done.stderr
    assert str(nested / 'model.json') in done.stderr
    assert 'native-parity-real' in done.stderr


def test_a_broken_link_behind_a_linked_folder_is_found(rnd: Round, tmp_path: Path) -> None:
    _parity_inputs(rnd, tmp_path / 'in')
    store = tmp_path / 'store'
    store.mkdir()
    (store / 'w.pt').symlink_to(tmp_path / 'removed' / 'w.pt')
    (tmp_path / 'in' / 'OP_PARITY_SOURCES' / 'linked').symlink_to(store)
    done = rnd.run('--preflight', '--only', 'native-parity-real')
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'linked/w.pt' in done.stderr


def test_an_unset_parity_input_is_named_with_its_section(rnd: Round, tmp_path: Path) -> None:
    _parity_inputs(rnd, tmp_path / 'in', omit='OP_PARITY_WORDS')
    done = rnd.run('--preflight', '--only', 'native-parity-real')
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'native_parity.OP_PARITY_WORDS' in done.stderr


def test_a_parity_input_that_does_not_exist_is_refused(rnd: Round, tmp_path: Path) -> None:
    _parity_inputs(rnd, tmp_path / 'in')
    (tmp_path / 'in' / 'OP_PARITY_COCO').rmdir()
    done = rnd.run('--preflight', '--only', 'native-parity-real')
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'OP_PARITY_COCO' in done.stderr


def test_sound_parity_inputs_pass_and_the_tier_runs_without_exporting_them(
    rnd: Round, tmp_path: Path
) -> None:
    _parity_inputs(rnd, tmp_path / 'in')
    (rnd.out / '.built' / 'archive-gpu').write_text('')
    done = rnd.run('--only', 'native-parity-real')
    assert done.returncode != 3, done.stdout + done.stderr
    log = (rnd.out / 'native-parity-real.log').read_text()
    assert 'run_real.py' in log
    assert 'NOT RUN' not in log
    assert 'not a valid identifier' not in done.stderr + log


def test_a_broken_link_under_a_shared_input_of_another_tier_names_that_tier(
    rnd: Round, tmp_path: Path
) -> None:
    videos = tmp_path / 'videos'
    videos.mkdir()
    (videos / 'clip.mp4').symlink_to(tmp_path / 'removed.mp4')
    rnd.inputs.write_text(f'OP_VIDEO_SET_V={videos}\n')
    done = rnd.run('--preflight', '--only', 'py-host-data')
    assert done.returncode == 3, done.stdout + done.stderr
    assert f'{videos / "clip.mp4"}' in done.stderr
    assert 'py-host-data' in done.stderr

"""``model_cache_move_weights`` (scripts/lib/bind_dirs.sh): the 0.8.0 upgrade moves the source weights of an
install with no OP_MODEL_CACHE_DIR from ``./pytorch_models`` to ``./cache/pytorch_models`` once.

The weights are the owner's downloads and uploads: the move never loses a file. It renames (same disk) or copies
and verifies byte for byte before it removes the old folder (other disk); it refuses when both places hold files;
a second run does nothing. No Docker: temp folders and bash only.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed


def _run(root: Path, *flags: str, env: str = '') -> subprocess.CompletedProcess[str]:
    script = f'{env} source {REPO_ROOT}/scripts/lib/bind_dirs.sh; model_cache_move_weights "$1" {" ".join(flags)}'
    return subprocess.run(
        ['bash', '-c', script, 'x', str(root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _old(root: Path) -> Path:
    old = root / 'pytorch_models'
    (old / 'plate_detector').mkdir(parents=True)
    (old / 'yolo26s.pt').write_bytes(b'yolo-weights')
    (old / 'plate_detector' / 'plate_detector.pt').write_bytes(b'owner-detector')
    return old


def _tree(path: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob('*')) if p.is_file()
    }


def test_the_folder_moves_whole_and_the_old_place_is_gone(tmp_path: Path) -> None:
    before = _tree(_old(tmp_path))
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not (tmp_path / 'pytorch_models').exists()
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before
    assert 'pytorch_models' in done.stderr
    assert str(tmp_path / 'cache' / 'pytorch_models') in done.stderr


def test_a_second_run_does_nothing(tmp_path: Path) -> None:
    _old(tmp_path)
    assert _run(tmp_path).returncode == 0
    moved = _tree(tmp_path / 'cache' / 'pytorch_models')
    again = _run(tmp_path)
    assert again.returncode == 0, again.stderr
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == moved
    assert not (tmp_path / 'pytorch_models').exists()


def test_an_install_with_no_old_folder_is_left_alone(tmp_path: Path) -> None:
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not (tmp_path / 'cache').exists()


def test_a_dry_run_prints_the_move_and_changes_nothing(tmp_path: Path) -> None:
    before = _tree(_old(tmp_path))
    done = _run(tmp_path, '--dry-run')
    assert done.returncode == 0, done.stderr
    assert 'DRY' in done.stderr
    assert _tree(tmp_path / 'pytorch_models') == before
    assert not (tmp_path / 'cache').exists()


@pytest.mark.parametrize('line', ['OP_MODEL_CACHE_DIR=/srv/shared', 'OP_MODEL_CACHE_DIR=rel'])
def test_a_set_model_cache_dir_means_nothing_moves(tmp_path: Path, line: str) -> None:
    before = _tree(_old(tmp_path))
    (tmp_path / '.env').write_text(f'OP_FOO=1\n{line}\n')
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert _tree(tmp_path / 'pytorch_models') == before
    assert not (tmp_path / 'cache').exists()


def test_a_model_cache_dir_given_in_the_environment_means_nothing_moves(tmp_path: Path) -> None:
    before = _tree(_old(tmp_path))
    done = _run(tmp_path, env='export OP_MODEL_CACHE_DIR=/srv/shared;')
    assert done.returncode == 0, done.stderr
    assert _tree(tmp_path / 'pytorch_models') == before


def test_files_in_both_places_are_refused_naming_both_and_nothing_is_touched(
    tmp_path: Path,
) -> None:
    before = _tree(_old(tmp_path))
    kept = tmp_path / 'cache' / 'pytorch_models'
    kept.mkdir(parents=True)
    (kept / 'other.pt').write_bytes(b'already-here')
    done = _run(tmp_path)
    assert done.returncode != 0
    assert str(tmp_path / 'pytorch_models') in done.stderr
    assert str(kept) in done.stderr
    assert _tree(tmp_path / 'pytorch_models') == before
    assert _tree(kept) == {'other.pt': b'already-here'}


def test_an_empty_destination_folder_is_filled_by_the_move(tmp_path: Path) -> None:
    before = _tree(_old(tmp_path))
    (tmp_path / 'cache' / 'pytorch_models').mkdir(parents=True)
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before
    assert not (tmp_path / 'pytorch_models').exists()


def test_an_old_folder_with_no_files_is_removed_beside_a_filled_destination(
    tmp_path: Path,
) -> None:
    (tmp_path / 'pytorch_models').mkdir()
    (tmp_path / 'pytorch_models' / '.gitkeep').write_bytes(b'')
    kept = tmp_path / 'cache' / 'pytorch_models'
    kept.mkdir(parents=True)
    (kept / 'a.pt').write_bytes(b'a')
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not (tmp_path / 'pytorch_models').exists()
    assert _tree(kept) == {'a.pt': b'a'}


def test_a_symlinked_old_folder_keeps_pointing_at_the_same_weights(tmp_path: Path) -> None:
    real = tmp_path / 'nas' / 'weights'
    real.mkdir(parents=True)
    (real / 'm.pt').write_bytes(b'nas')
    root = tmp_path / 'inst'
    root.mkdir()
    (root / 'pytorch_models').symlink_to('../nas/weights')
    done = _run(root)
    assert done.returncode == 0, done.stderr
    moved = root / 'cache' / 'pytorch_models'
    assert moved.is_symlink()
    assert moved.resolve() == real.resolve()
    assert (moved / 'm.pt').read_bytes() == b'nas'
    assert not (root / 'pytorch_models').is_symlink()
    assert (real / 'm.pt').read_bytes() == b'nas'


def _across_disks(root: Path, *, damaging_cp: bool) -> subprocess.CompletedProcess[str]:
    """Run the move with a `stat` that reports two disks, so the copy path is taken."""
    shim = root / 'bin'
    shim.mkdir()
    if damaging_cp:
        # a `cp` that drops the last byte of every file it copies: a damaged copy on the new disk
        (shim / 'cp').write_text(
            '#!/bin/bash\n/bin/cp "$@" || exit $?\nfor a; do last="$a"; done\n'
            'find "$last" -type f -exec truncate -s -1 {} + 2>/dev/null\nexit 0\n'
        )
        (shim / 'cp').chmod(0o755)
    (shim / 'stat').write_text(
        '#!/bin/bash\n[[ "$*" == *%d* ]] && { echo $RANDOM$RANDOM; exit 0; }\nexec /usr/bin/stat "$@"\n'
    )
    (shim / 'stat').chmod(0o755)
    script = f'PATH={shim}:$PATH; source {REPO_ROOT}/scripts/lib/bind_dirs.sh; model_cache_move_weights "$1"'
    return subprocess.run(
        ['bash', '-c', script, 'x', str(root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_across_disks_the_copy_is_verified_then_the_old_folder_is_removed(tmp_path: Path) -> None:
    before = _tree(_old(tmp_path))
    done = _across_disks(tmp_path, damaging_cp=False)
    assert done.returncode == 0, done.stderr
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before
    assert not (tmp_path / 'pytorch_models').exists()
    assert not (tmp_path / 'cache' / 'pytorch_models.moving').exists()


def test_a_copy_that_does_not_match_leaves_the_old_folder_in_place(tmp_path: Path) -> None:
    before = _tree(_old(tmp_path))
    done = _across_disks(tmp_path, damaging_cp=True)
    assert done.returncode != 0
    assert _tree(tmp_path / 'pytorch_models') == before
    assert not (tmp_path / 'cache' / 'pytorch_models').exists()
    assert not (tmp_path / 'cache' / 'pytorch_models.moving').exists()


def test_identical_files_in_both_places_end_with_the_old_folder_removed(tmp_path: Path) -> None:
    """A run that stopped between the verified copy and the removal is finished by the next one."""
    before = _tree(_old(tmp_path))
    kept = tmp_path / 'cache' / 'pytorch_models'
    (kept / 'plate_detector').mkdir(parents=True)
    for name, data in before.items():
        (kept / name).write_bytes(data)
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not (tmp_path / 'pytorch_models').exists()
    assert _tree(kept) == before


def _installed_with_old_weights(shimmed: Shimmed) -> Path:
    """A 0.7.0 install: set up once, its weights in the old root folder."""
    assert configure(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    (inst / 'cache' / 'pytorch_models').rmdir()
    _old(inst)
    return inst


def test_the_installer_rerun_moves_the_old_weights_folder_into_the_model_cache(
    shimmed: Shimmed,
) -> None:
    inst = _installed_with_old_weights(shimmed)
    before = _tree(inst / 'pytorch_models')
    done = configure(shimmed)
    assert done.returncode == 0, done.stderr
    assert _tree(inst / 'cache' / 'pytorch_models') == before
    assert not (inst / 'pytorch_models').exists()


def test_an_installer_dry_run_prints_the_move_and_leaves_the_weights_alone(
    shimmed: Shimmed,
) -> None:
    inst = _installed_with_old_weights(shimmed)
    before = _tree(inst / 'pytorch_models')
    done = dry(shimmed)
    assert done.returncode == 0, done.stderr
    assert 'would move' in done.stderr + done.stdout
    assert _tree(inst / 'pytorch_models') == before
    assert not (inst / 'cache' / 'pytorch_models').exists()


def test_the_installer_stops_and_keeps_every_file_when_both_places_hold_weights(
    shimmed: Shimmed,
) -> None:
    inst = _installed_with_old_weights(shimmed)
    before = _tree(inst / 'pytorch_models')
    (inst / 'cache' / 'pytorch_models').mkdir()
    (inst / 'cache' / 'pytorch_models' / 'other.pt').write_bytes(b'other')
    done = configure(shimmed)
    assert done.returncode != 0
    assert 'hold files' in done.stderr
    assert _tree(inst / 'pytorch_models') == before
    assert _tree(inst / 'cache' / 'pytorch_models') == {'other.pt': b'other'}

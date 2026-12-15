"""``model_cache_move_weights`` (scripts/lib/weights_move.sh): the cases where a careless move would lose weights.

The same folder reached by two names, a run stopped half way, files the user may not touch, a full disk, odd file
names, an unreadable folder. Each case ends with the weights intact or with a message that says what to run. No Docker:
temp folders, bash and small PATH shims only.
"""

from __future__ import annotations

import os
import stat
import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

LIB = REPO_ROOT / 'scripts' / 'lib'


def _sh(
    body: str, root: Path, shims: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run `body` with the libs sourced; each shim is a script placed first on PATH (`$REAL` is the real tool)."""
    path = ''
    if shims:
        shim_dir = root.parent / f'{root.name}-shims'
        shim_dir.mkdir()
        for name, script in shims.items():
            (shim_dir / name).write_text(f'#!/bin/bash\n{script}\n')
            (shim_dir / name).chmod(0o755)
        path = f'PATH={shim_dir}:$PATH; '
    script = f'{path}source {LIB}/bind_dirs.sh; {body}'
    return subprocess.run(
        ['bash', '-c', script, 'x', str(root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _move(
    root: Path, *flags: str, shims: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return _sh(f'model_cache_move_weights "$1" {" ".join(flags)}', root, shims)


TWO_DISKS = {
    'stat': '[[ "$*" == *%d* ]] && { echo $RANDOM$RANDOM; exit 0; }\nexec /usr/bin/stat "$@"'
}


def _weights(path: Path, files: dict[str, bytes] | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name, data in (files or {'a.pt': b'aaa', 'sub/b.onnx': b'bbb'}).items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_bytes(data)
    return path


def _tree(path: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob('*')) if p.is_file()
    }


# --- B1: the old and the new place are the same folder -------------------------------------------------------


def test_a_cache_link_to_the_install_folder_is_refused_and_no_file_is_removed(
    tmp_path: Path,
) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    (tmp_path / 'cache').symlink_to('.')
    done = _move(tmp_path)
    assert done.returncode != 0
    assert 'same folder' in done.stderr
    assert _tree(old) == before


def test_a_new_place_that_links_to_the_old_one_is_refused(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    (tmp_path / 'cache').mkdir()
    (tmp_path / 'cache' / 'pytorch_models').symlink_to('../pytorch_models')
    done = _move(tmp_path)
    assert done.returncode != 0
    assert _tree(old) == before


def test_a_new_place_inside_the_old_one_is_refused(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    (old / 'inner').mkdir()
    before = _tree(old)
    (tmp_path / 'cache').symlink_to('pytorch_models/inner')
    done = _move(tmp_path)
    assert done.returncode != 0
    assert 'one inside the other' in done.stderr
    assert _tree(old) == before


def test_an_old_link_to_the_new_place_is_dropped_and_the_weights_stay(tmp_path: Path) -> None:
    new = _weights(tmp_path / 'cache' / 'pytorch_models')
    before = _tree(new)
    (tmp_path / 'pytorch_models').symlink_to('cache/pytorch_models')
    done = _move(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not (tmp_path / 'pytorch_models').is_symlink()
    assert _tree(new) == before


# --- S2: a run that stopped half way ------------------------------------------------------------------------


def test_a_final_removal_that_failed_is_finished_by_the_next_run(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    failing_rm = {
        'rm': 'for a; do [[ "$a" == */pytorch_models ]] && exit 1; done\nexec /bin/rm "$@"'
    }
    first = _move(tmp_path, shims={**TWO_DISKS, **failing_rm})
    assert first.returncode != 0
    assert 'next run finishes it' in first.stderr
    new = tmp_path / 'cache' / 'pytorch_models'
    assert _tree(new) == before
    assert _tree(old) == before
    second = _move(tmp_path)
    assert second.returncode == 0, second.stderr
    assert not old.exists()
    assert _tree(new) == before


def test_an_old_folder_that_is_a_subset_of_the_new_one_is_dropped(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models', {'a.pt': b'aaa'})
    new = _weights(tmp_path / 'cache' / 'pytorch_models', {'a.pt': b'aaa', 'extra.pt': b'e'})
    done = _move(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not old.exists()
    assert _tree(new) == {'a.pt': b'aaa', 'extra.pt': b'e'}


def test_an_old_file_that_differs_in_the_new_place_is_refused(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models', {'a.pt': b'aaa'})
    new = _weights(tmp_path / 'cache' / 'pytorch_models', {'a.pt': b'CHANGED', 'extra.pt': b'e'})
    done = _move(tmp_path)
    assert done.returncode != 0
    assert _tree(old) == {'a.pt': b'aaa'}
    assert _tree(new) == {'a.pt': b'CHANGED', 'extra.pt': b'e'}


def test_two_links_to_one_target_are_the_finished_state(tmp_path: Path) -> None:
    real = _weights(tmp_path / 'nas' / 'weights')
    before = _tree(real)
    root = tmp_path / 'inst'
    (root / 'cache').mkdir(parents=True)
    (root / 'pytorch_models').symlink_to(real)
    (root / 'cache' / 'pytorch_models').symlink_to(real)
    done = _move(root)
    assert done.returncode == 0, done.stderr
    assert not (root / 'pytorch_models').is_symlink()
    assert (root / 'cache' / 'pytorch_models').is_symlink()
    assert _tree(real) == before


# --- S3: files the user may not touch -----------------------------------------------------------------------


@pytest.mark.parametrize('cache_exists', [False, True])
def test_a_folder_the_user_may_not_move_stops_with_the_command_to_run(
    tmp_path: Path, cache_exists: bool
) -> None:
    assert os.getuid() != 0, 'root can write anywhere: run as a normal user'
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    if cache_exists:
        (tmp_path / 'cache').mkdir()
    tmp_path.chmod(0o500)
    try:
        done = _move(tmp_path)
    finally:
        tmp_path.chmod(0o700)
    assert done.returncode != 0
    assert 'another user' in done.stderr
    assert ('mv --' if cache_exists else 'mkdir -p --') in done.stderr
    assert 'Nothing was lost' in done.stderr
    assert _tree(old) == before


# --- S4, S5: an unreadable folder, an empty old folder next to a link --------------------------------------


def test_an_unreadable_subfolder_does_not_stop_a_strict_script_and_is_moved(tmp_path: Path) -> None:
    assert os.getuid() != 0, 'root reads everything: run as a normal user'
    old = _weights(tmp_path / 'pytorch_models', {'a.pt': b'aaa', 'locked/x.pt': b'x'})
    (old / 'locked').chmod(0)
    try:
        done = _sh('set -euo pipefail; model_cache_move_weights "$1"; echo after', tmp_path)
        assert done.returncode == 0, done.stderr
        assert 'after' in done.stdout
        assert not old.exists()
    finally:
        (tmp_path / 'cache' / 'pytorch_models' / 'locked').chmod(0o700)
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == {'a.pt': b'aaa', 'locked/x.pt': b'x'}


def test_an_empty_old_folder_is_dropped_even_when_the_new_place_is_a_link(tmp_path: Path) -> None:
    (tmp_path / 'pytorch_models').mkdir()
    (tmp_path / 'pytorch_models' / '.gitkeep').write_bytes(b'')
    (tmp_path / 'cache').mkdir()
    (tmp_path / 'cache' / 'pytorch_models').symlink_to(_weights(tmp_path / 'elsewhere'))
    done = _move(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not (tmp_path / 'pytorch_models').exists()
    assert _tree(tmp_path / 'elsewhere') == {'a.pt': b'aaa', 'sub/b.onnx': b'bbb'}


# --- S6: the copy across disks needs room --------------------------------------------------------------------

FULL_DISK = {
    'df': 'echo "Filesystem 1024-blocks Used Available Capacity Mounted on"; echo "x 100 99 1 99% /"',
    **TWO_DISKS,
}


@pytest.mark.parametrize('flags', [(), ('--dry-run',)])
def test_a_copy_without_room_is_refused_before_anything_is_copied(
    tmp_path: Path, flags: tuple[str, ...]
) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    done = _move(tmp_path, *flags, shims=FULL_DISK)
    assert done.returncode != 0
    assert 'GB free' in done.stderr
    assert _tree(old) == before
    assert not (tmp_path / 'cache' / 'pytorch_models').exists()
    assert not (tmp_path / 'cache' / 'pytorch_models.moving').exists()


# --- S7: odd names, read-only files, empty folders in the new place, the other call sites --------------------

ODD = {
    'a b.pt': b'1',
    '-x.pt': b'2',
    'new\nline.pt': b'3',
    'ünï.pt': b'4',
    '$(touch pwned).pt': b'5',
    "it's.pt": b'6',
    'sub dir/with space.onnx': b'7',
}


@pytest.mark.parametrize('across', [False, True])
def test_odd_file_names_survive_both_ways_of_moving(tmp_path: Path, across: bool) -> None:
    old = _weights(tmp_path / 'pytorch_models', ODD)
    before = _tree(old)
    done = _move(tmp_path, shims=TWO_DISKS if across else None)
    assert done.returncode == 0, done.stderr
    assert not old.exists()
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before
    assert not (tmp_path / 'pwned').exists()


@pytest.mark.parametrize('across', [False, True])
def test_read_only_files_and_folders_are_moved(tmp_path: Path, across: bool) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    (old / 'a.pt').chmod(0o444)
    (old / 'sub').chmod(0o555)
    try:
        done = _move(tmp_path, shims=TWO_DISKS if across else None)
        assert done.returncode == 0, done.stderr
    finally:
        for p in (
            tmp_path / 'pytorch_models' / 'sub',
            tmp_path / 'cache' / 'pytorch_models' / 'sub',
        ):
            if p.exists():
                p.chmod(0o755)
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == {'a.pt': b'aaa', 'sub/b.onnx': b'bbb'}
    mode = stat.S_IMODE((tmp_path / 'cache' / 'pytorch_models' / 'a.pt').stat().st_mode)
    assert mode == 0o444


def test_a_new_place_holding_only_empty_folders_is_filled_by_the_move(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    (tmp_path / 'cache' / 'pytorch_models' / 'empty' / 'deeper').mkdir(parents=True)
    (tmp_path / 'cache' / 'pytorch_models' / '.gitkeep').write_bytes(b'')
    done = _move(tmp_path)
    assert done.returncode == 0, done.stderr
    assert not old.exists()
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before


def test_ensure_bind_mount_dirs_moves_the_old_folder(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    done = _sh('log_error() { echo "$@" >&2; }; ensure_bind_mount_dirs "$1"', tmp_path)
    assert done.returncode == 0, done.stderr
    assert not old.exists()
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before


def test_setup_create_directories_moves_the_old_folder(tmp_path: Path) -> None:
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    done = _sh(
        'print_section() { :; }; log_info() { :; }; log_success() { :; }; '
        f'PROJECT_DIR="$1"; source {LIB}/setup_prereq.sh; create_directories',
        tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert not old.exists()
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before


def test_make_up_prepares_the_weights_folder_like_the_installer(tmp_path: Path) -> None:
    """`make up` runs ensure-host-bind-mount-dirs before compose: it must move the old folder and make the new one,
    or compose mounts an empty root-owned folder over the weights."""
    recipe = subprocess.run(
        ['make', '-n', '-C', str(REPO_ROOT), 'ensure-host-bind-mount-dirs'],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    lines = [x for x in recipe.splitlines() if 'model_cache_move_weights' in x]
    assert len(lines) == 1, recipe
    assert 'model_cache_make_dirs' in lines[0]
    old = _weights(tmp_path / 'pytorch_models')
    before = _tree(old)
    (tmp_path / 'scripts').symlink_to(REPO_ROOT / 'scripts')
    done = subprocess.run(
        ['bash', '-c', lines[0]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert not old.exists()
    assert _tree(tmp_path / 'cache' / 'pytorch_models') == before
    assert (tmp_path / 'cache' / 'vllm').is_dir()

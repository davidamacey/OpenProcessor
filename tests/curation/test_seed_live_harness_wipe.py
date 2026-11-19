"""The harness wipe empties the state folders and keeps them (bind-mounted by other containers)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scripts.curation.seed_live_harness import empty_folder


if TYPE_CHECKING:
    from pathlib import Path


def test_empty_folder_removes_contents_and_keeps_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / 'projects'
    (folder / 'a' / 'b').mkdir(parents=True)
    (folder / 'a' / 'b' / 'x.json').write_text('{}')
    (folder / 'top.txt').write_text('t')
    inode = folder.stat().st_ino

    empty_folder(folder)

    assert folder.is_dir()
    assert list(folder.iterdir()) == []
    assert folder.stat().st_ino == inode


def test_empty_folder_of_a_missing_folder_is_a_no_op(tmp_path: Path) -> None:
    empty_folder(tmp_path / 'absent')
    assert not (tmp_path / 'absent').exists()

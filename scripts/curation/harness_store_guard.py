"""Refuse to seed the live harness on a store that holds the files of another database.

A project's files live in ``store/projects/<projects.lock_key>/``, and the key is a database
identity counter. The harness's PostgreSQL has no volume, so a fresh ``up`` restarts the counter
at 1 while ``docker/test/verify-data/store`` (a bind mount) still holds the folders of the
projects of the earlier database: a new project then shares a folder name with a stale one, and
the checks that count new folders (and any file name that repeats) read the old project's files.
A deleted project leaves no files behind (its originals and derived files are forgotten), so a
folder that holds files and names no project of this database is stale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


def stale_project_folders(projects_dir: Path, known_keys: set[int]) -> list[Path]:
    """The folders of ``projects_dir`` that hold a file and are not the folder of a known project."""
    if not projects_dir.is_dir():
        return []
    stale = []
    for folder in sorted(projects_dir.iterdir()):
        if not folder.is_dir() or folder.name in {str(key) for key in known_keys}:
            continue
        if any(path.is_file() for path in folder.rglob('*')):
            stale.append(folder)
    return stale


def refusal_message(stale: list[Path], store_projects: Path) -> str:
    names = ', '.join(folder.name for folder in stale)
    return (
        f'the store holds project folders of another database ({names}) that no project of this '
        f'database owns, so a new project would share a folder with an old one. Move them (or the '
        f'whole verify-data folder, default docker/test/verify-data) out of the way and bring the '
        f'harness up again: seen from the seed container they are in {store_projects}/'
    )

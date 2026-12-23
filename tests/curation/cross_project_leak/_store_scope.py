"""The derived-file store, seen from the isolation sweep: a read may cut a file, but only under the
bound project's key (``projects/<project key>/``, ``src/domain/derived_keys.py``)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def files_under(root: str) -> Iterator[os.DirEntry[str]]:
    """Every file under ``root`` (none when it does not exist). The sweep lists the same trees around each
    route: ``os.scandir`` says what an entry is without the ``stat`` and the path object ``Path.rglob`` makes."""
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    yield from files_under(entry.path)
                elif entry.is_file():
                    yield entry
    except FileNotFoundError:
        return


def store_files(store: Path) -> frozenset[str]:
    """Every file under ``store``, as a path relative to it."""
    root = str(store)
    return frozenset(entry.path[len(root) + 1 :] for entry in files_under(root))


def added_outside_project(
    before: frozenset[str], after: frozenset[str], project_key: int
) -> list[str]:
    """The files added between two listings that do not lie under ``projects/<project_key>/``."""
    prefix = f'projects/{project_key}/'
    return sorted(p for p in after - before if not p.startswith(prefix))


def files_of_project(store: Path, project_key: int) -> frozenset[str]:
    """The files under ``projects/<project_key>/`` of ``store``."""
    prefix = f'projects/{project_key}/'
    return frozenset(p for p in store_files(store) if p.startswith(prefix))

"""The derived-file store, seen from the isolation sweep: a read may cut a file, but only under the
bound project's key (``projects/<project key>/``, ``src/domain/derived_keys.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


def store_files(store: Path) -> frozenset[str]:
    """Every file under ``store``, as a path relative to it."""
    return frozenset(p.relative_to(store).as_posix() for p in store.rglob('*') if p.is_file())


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

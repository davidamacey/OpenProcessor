"""A costly result built once per test run and read by every xdist worker.

The recipe of the pytest-xdist how-to, "Making session-scoped fixtures execute only once": a file in the
folder all workers of a run share, behind a file lock. This one is a function and not a fixture, for helpers that
are imported (``_full_app.full_openapi``). ``tests/conftest.py`` names the folder at the start of a session; with no
xdist, or with no folder named, the result is built once per process.
"""

from __future__ import annotations

import fcntl
import hashlib
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_FOLDER: list[Path] = []
_HELD: dict[str, str] = {}


def share_in(folder: Path | None) -> None:
    """Share the results of this process's run in ``folder`` (``None``: share nothing)."""
    _FOLDER.clear()
    _HELD.clear()
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        _FOLDER.append(folder)


def once(key: str, build: Callable[[], str]) -> str:
    """The text ``build`` returns for ``key``: built by the first process that asks, read by the others.

    ``key`` names everything the text depends on. A build that raises leaves nothing behind, so the next caller
    builds again and meets the same error by itself."""
    if key not in _HELD:
        _HELD[key] = _shared(_FOLDER[0], key, build) if _FOLDER else build()
    return _HELD[key]


def _shared(folder: Path, key: str, build: Callable[[], str]) -> str:
    name = hashlib.sha256(key.encode()).hexdigest()[:24]
    target = folder / f'{name}.txt'
    with (folder / f'{name}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            part = folder / f'{name}.part'
            part.write_text(build(), encoding='utf-8')
            part.replace(target)
    return target.read_text(encoding='utf-8')

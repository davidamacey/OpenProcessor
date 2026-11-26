"""The local scratch folder of a bucket store: where files for tools live before and after a transfer.

A bucket has no paths, so ffmpeg writes (``reserve_path``) and reads (``fetch``) ordinary files
here. Nothing outside the scratch root is ever created or removed through this module.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from src.config.storage import scratch_root


if TYPE_CHECKING:
    from pathlib import Path


def require_inside(path: Path, root: Path) -> Path:
    """``path`` resolved, when it lies strictly inside ``root``; ``ValueError`` otherwise."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
        raise ValueError(f'{str(path)!r} is not inside the scratch root {str(root)!r}')
    return resolved


def remove_inside(path: Path) -> None:
    """Delete a scratch file or folder; refuses a path outside ``OP_STORAGE_SCRATCH_ROOT``.

    A path that is already gone is not an error.
    """
    resolved = require_inside(path, scratch_root())
    if resolved.is_dir():
        shutil.rmtree(resolved)
    else:
        resolved.unlink(missing_ok=True)

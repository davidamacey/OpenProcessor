"""The local scratch folder of a bucket store: where files for tools live before and after a transfer.

A bucket has no paths, so ffmpeg writes (``reserve_path``) and reads (``fetch``) ordinary files
here. Nothing outside the scratch root is ever created or removed through this module.
"""

from __future__ import annotations

import errno
import os
import shutil
from typing import TYPE_CHECKING

from src.config.storage import scratch_root


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from src.clients.storage.roots import RootedStore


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


class ScratchSpaceError(OSError):
    """The scratch volume has too little free space for a download: refused before it starts."""


def require_free_space(folder: Path, needed_bytes: int, *, margin: float = 1.1) -> None:
    """Refuse when the volume of ``folder`` has less than ``needed_bytes * margin`` free.

    Raises:
        ScratchSpaceError: names the bytes needed (with the margin) and the bytes free.
    """
    free = shutil.disk_usage(folder).free
    needed = int(needed_bytes * margin)
    if needed > free:
        raise ScratchSpaceError(
            f'not enough free space on the scratch volume: the download needs {needed:,} bytes '
            f'(its size plus {round((margin - 1) * 100)}%), {free:,} are free'
        )


def download_tree(store: RootedStore, key: str, dest: Path) -> int:
    """Download everything under the bucket ``key`` into ``dest`` (a folder inside a scratch folder,
    or the scratch folder itself), after checking that the volume has room for it.

    Raises:
        ScratchSpaceError: the volume lacks the room; nothing is downloaded.
        FileNotFoundError: the bucket holds nothing under ``key``.
    """
    require_free_space(dest if dest.exists() else dest.parent, store.tree_size(key))
    return store.fetch_tree(key, dest)


JOBS_DIR = 'jobs'


class ScratchFolder:
    """The folder one job owns under the scratch root: ``<scratch root>/jobs/<job id>/``.

    Made empty on construction (a folder a killed run of the same job id left is cleared first)
    and removed by :meth:`remove`, which the ``with`` block calls on every exit, so a failed,
    cancelled or finished job leaves nothing. Two jobs never share a folder. A worker that is
    killed outright leaves its folder until the next run of that job id clears it.
    """

    def __init__(self, job_id: str) -> None:
        if not job_id or job_id in {'.', '..'} or any(c in job_id for c in '/\\\x00'):
            raise ValueError(f'unsafe job id for a scratch folder: {job_id!r}')
        self.path: Path = scratch_root() / JOBS_DIR / job_id
        remove_inside(self.path)
        self.path.mkdir(parents=True)

    def remove(self) -> None:
        """Delete the folder and what it holds; refuses a path outside the scratch root."""
        remove_inside(self.path)

    def __enter__(self) -> ScratchFolder:
        return self

    def __exit__(self, *_: object) -> None:
        self.remove()


def place_all(sources: Sequence[Path], targets: Sequence[Path]) -> None:
    """Give a tool each file under the name it expects: a hard link when the volumes allow, else a copy.

    The targets are scratch files; a source is only read.
    """
    for source, target in zip(sources, targets, strict=True):
        try:
            os.link(source, target)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK):
                raise
            shutil.copyfile(source, target)


def rewrite_each(files: Sequence[tuple[Path, Callable[[bytes], bytes]]]) -> None:
    """Replace each scratch file by what its function makes of its bytes.

    The new file is a new one: the old name is removed first, so a hard link made by :func:`place_all` keeps the
    bytes of the file it points at. A function that raises leaves its file as it was.
    """
    for path, make in files:
        data = make(path.read_bytes())
        path.unlink()
        path.write_bytes(data)

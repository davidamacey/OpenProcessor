"""``op.periodic.phone_upload_sweep``: remove what an unfinished phone upload left in tusd's folder.

tusd's file store has no expiry option (``-help`` of v2.10.4 and the configuration page list none), and it
never removes the files of a finished upload either (the front's ``adopt_upload`` moves the data away
and leaves the ``<id>.info``). One upload is the files of one id: ``<id>``, ``<id>.info`` and a lock
file. An upload is removed when its newest file is older than ``OP_PHONE_UPLOAD_EXPIRE_H`` (default 72 h),
so a phone that sends one file in pieces over days is never cut while it is still sending (the data file's
modification time moves with every chunk; the ``.info`` file is written only at creation).

Only plain files directly in the upload folder are touched; a directory or a link is left alone. One
tick looks at most at :data:`MAX_ENTRIES` entries and removes at most :data:`MAX_UPLOADS` uploads, so
it ends inside the tick limit and a larger backlog takes several ticks. It is idempotent (a file that
is already gone is fine), so it takes no lock and two ticks may overlap.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.config.phone import upload_expire_hours, upload_root
from src.core.logging import get_logger
from src.services.periodic.runner import PeriodicTickError, TickReport


if TYPE_CHECKING:
    from pathlib import Path

MAX_ENTRIES: Final = 20_000
MAX_UPLOADS: Final = 2_000
_SUFFIXES: Final = ('.info', '.lock')
FOLDER: Final = 'phone-uploads'

logger = get_logger(__name__)


@dataclass(frozen=True)
class SweepCounts:
    uploads: int
    files: int


def _upload_id(name: str) -> str:
    for suffix in _SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def sweep(root: Path, now: float, max_age_s: float) -> SweepCounts:
    """Remove the uploads in ``root`` whose newest file is older than ``max_age_s`` at ``now``."""
    newest: dict[str, float] = {}
    files: dict[str, list[str]] = {}
    with os.scandir(root) as entries:
        for position, entry in enumerate(entries):
            if position >= MAX_ENTRIES:
                break
            if not entry.is_file(follow_symlinks=False):
                continue
            key = _upload_id(entry.name)
            newest[key] = max(newest.get(key, 0.0), entry.stat(follow_symlinks=False).st_mtime)
            files.setdefault(key, []).append(entry.name)
    expired = sorted(key for key, mtime in newest.items() if now - mtime > max_age_s)
    removed = 0
    for key in expired[:MAX_UPLOADS]:
        for name in files[key]:
            try:
                (root / name).unlink()
            except FileNotFoundError:
                continue
            removed += 1
    return SweepCounts(uploads=min(len(expired), MAX_UPLOADS), files=removed)


async def tick() -> TickReport:
    """Sweep tusd's folder once. A deployment that has no such folder here has nothing to sweep: the
    folder is made by ``volumes-init`` and mounted into the periodic worker (``subpath``)."""
    root = upload_root()
    folder = await asyncio.to_thread(os.path.isdir, root)
    if not folder:
        msg = f'phone_upload_sweep: {root} is not a folder this worker can see'
        raise PeriodicTickError(msg)
    try:
        counts = await asyncio.to_thread(sweep, root, time.time(), upload_expire_hours() * 3600.0)
    except OSError as exc:
        msg = f'phone_upload_sweep: the folder could not be read ({type(exc).__name__})'
        raise PeriodicTickError(msg) from None
    if counts.uploads:
        logger.info('phone_upload_sweep_removed', uploads=counts.uploads, files=counts.files)
    return TickReport(done=[FOLDER])

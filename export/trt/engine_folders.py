"""Engine folders on disk: a scratch folder names the build that owns it, and a finished engine is moved into
place in one rename, so a reader finds a whole engine or none. ``trt/`` and the model cache use the same steps."""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

from src.utils.atomic_write import atomic_write_bytes
from src.utils.http_download import sha256_file
from trt import engine_key as ek


SCRATCH_PREFIX = '.tmp-'
ASIDE_PREFIX = '.old-'
SCRATCH_GRACE_S = 30 * 60  # a scratch folder younger than this is never pruned
_SCRATCH_OWNER = re.compile(r'^\.(?:tmp|old)-(\d+)-(\d+)-')


def process_start(pid: int) -> str | None:
    """The start time of process ``pid`` in clock ticks since boot (field 22 of ``/proc/<pid>/stat``, proc(5)), or
    ``None`` when there is no such process or no ``/proc``."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return None
    # the command name is in parentheses and may hold spaces: the fields after it start at the last ')'
    return stat[stat.rindex(')') + 2 :].split()[19]


def scratch_prefix(kind: str = SCRATCH_PREFIX) -> str:
    """``.tmp-<pid>-<start>-``: a scratch folder names its owner, so a prune can tell a live build from a dead one
    (a reused pid has another start time). No file lock: the name is the claim (repository rule)."""
    pid = os.getpid()
    return f'{kind}{pid}-{process_start(pid) or 0}-'


def scratch_in_use(folder: Path, now: float | None = None) -> bool:
    """A scratch folder that a live build owns, or that is younger than the grace period."""
    if now is None:
        now = time.time()
    try:
        if now - folder.lstat().st_mtime < SCRATCH_GRACE_S:
            return True
    except OSError:
        return True
    owner = _SCRATCH_OWNER.match(folder.name)
    return owner is not None and process_start(int(owner[1])) == owner[2]


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def place(work: Path, trt_dir: Path, key: str) -> Path:
    """Move the finished scratch folder to ``trt_dir/key`` in one rename (folder mode 0755, files 0644, the
    parent directory synced after). An engine already there with the same plan (the same key, a rebuild after
    ``model.json`` changed) keeps its plan and gets the new ``engine.json`` in one atomic replace; a different plan
    is moved aside first and removed after, so a reader finds a whole engine or none."""
    for name in (ek.ENGINE_JSON, ek.ENGINE_PLAN):
        (work / name).chmod(0o644)
        with (work / name).open('rb') as handle:
            os.fsync(handle.fileno())
    work.chmod(0o755)
    target = trt_dir / key
    if target.is_dir() and not target.is_symlink():
        plan = target / ek.ENGINE_PLAN
        if (
            plan.is_file()
            and not plan.is_symlink()
            and sha256_file(plan) == sha256_file(work / ek.ENGINE_PLAN)
        ):
            atomic_write_bytes(target / ek.ENGINE_JSON, (work / ek.ENGINE_JSON).read_bytes())
            shutil.rmtree(work, ignore_errors=True)
            return target
    aside = None
    if target.exists() or target.is_symlink():
        aside = trt_dir / f'{scratch_prefix(ASIDE_PREFIX)}{key}'
        target.rename(aside)
    work.rename(target)
    _fsync_dir(trt_dir)
    if aside is not None:
        remove(aside)
    return target


def remove(folder: Path) -> None:
    """Delete ``folder``; a symbolic link is unlinked, never followed."""
    if folder.is_symlink():
        folder.unlink()
    else:
        shutil.rmtree(folder, ignore_errors=True)


def drop_dead_scratch(folder: Path) -> None:
    """Remove the scratch folders a killed build left in ``folder``."""
    for scratch in folder.glob('.*-*'):
        if scratch.is_dir() and not scratch_in_use(scratch):
            remove(scratch)

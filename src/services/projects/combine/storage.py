"""Where a combined photo's bytes live in the target, and putting them there.

A photo's ``storage_key`` says which of three cases it is (``parse_key``):

- ``store/projects/<key>/originals/<xx>/<sha256>``, a kept original: the front's ``keep`` copies it
  into the target's part of the store (a copy when the store cannot link), one call per page;
- ``source/project_state/<source slug>/uploads/<rest>``, a dataset-import copy in the source's own
  upload folder: the file is hard-linked (else copied) to ``<target upload root>/combined/<source
  slug>/<rest>``. Not under ``datasets/``: the target's upload sweep removes every ``datasets/``
  folder no import of the project names, and a hard link keeps the source file's age;
- any other key (a deployment source root or alias): shared as it is, nothing is copied.

The front's ``keep`` takes only landing keys and kept originals (never a ``source/project_state``
key), so the second case is Python's, through the key interface (``key_path``, ``file_key``).
"""

from __future__ import annotations

import asyncio
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.photo_path_keys import file_key, key_path
from src.config.project_context import ProjectHasNoKeyError
from src.config.storage import PROJECT_STATE_ROOT
from src.domain.storage_keys import STORE_ROOT, make_key, parse_key


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from src.config.projects import ProjectRecord

LinkResult = Literal['linked', 'copied', 'exists']
KeyKind = Literal['kept', 'copied', 'shared']

COMBINED_DIR = 'combined'
_UPLOADS = 'uploads'
_ORIGINALS = 'originals'


@dataclass(frozen=True)
class KeyPlan:
    """What a source photo's key becomes in the target."""

    kind: KeyKind
    source_key: str
    target_key: str | None
    """The key the target row holds; ``None`` for a ``kept`` original until the front answers."""
    path: Path | None = None
    """``copied``: the source file."""
    dest: Path | None = None
    """``copied``: where it is placed in the target."""


def link_or_copy(source: Path, dest: Path) -> LinkResult:
    """Hard-link ``source`` to ``dest`` (a copy across filesystems). Never
    touches the source."""
    if dest.exists():
        return 'exists'
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)
        return 'copied'
    return 'linked'


def _nearest_dev(path: Path) -> int | None:
    for candidate in (path, *path.parents):
        try:
            return candidate.stat().st_dev
        except OSError:
            continue
    return None


def byte_cost(plan: KeyPlan) -> Literal['link', 'copy', 'none']:
    """How :func:`place_files` will put the bytes of ``plan``, for the preview. A kept original is
    ``link`` (the front links it or copies it server-side, never through this process); a
    dataset-import file is ``none`` when it is already in place, ``link`` when the target's upload
    root is on the source file's device (the check ``link_or_copy`` makes by trying), else
    ``copy``; a shared key is ``none``. Blocking file system calls: run it in a thread."""
    if plan.kind == 'kept':
        return 'link'
    if plan.kind == 'shared' or plan.path is None or plan.dest is None:
        return 'none'
    if plan.dest.exists():
        return 'none'
    return 'link' if _nearest_dev(plan.path) == _nearest_dev(plan.dest) else 'copy'


def target_key(source_key: str, *, source: ProjectRecord, target: ProjectRecord) -> KeyPlan:
    """The plan for one source key. Raises ``ValueError`` for a key ``parse_key`` refuses (an unsafe
    part such as ``..``)."""
    parsed = parse_key(source_key)
    parts = parsed.parts
    if (
        parsed.root == STORE_ROOT
        and len(parts) == 5
        and parts[0] == 'projects'
        and parts[2] == _ORIGINALS
    ):
        return KeyPlan('kept', source_key, None)
    if (
        parsed.root == 'source'
        and len(parts) >= 4
        and parts[0] == PROJECT_STATE_ROOT
        and parts[1] == source.slug
        and parts[2] == _UPLOADS
    ):
        dest = target.resources.upload_root.joinpath(COMBINED_DIR, source.slug, *parts[3:])
        return KeyPlan('copied', source_key, file_key(str(dest)), key_path(source_key), dest)
    return KeyPlan('shared', source_key, source_key)


def original_key(target: ProjectRecord, sha256: str) -> str:
    """The key ``keep`` gives an original of ``target``: named by its content, so it is known before
    and after the file is placed."""
    if target.lock_key is None:
        msg = f"project '{target.slug}' has no lock_key"
        raise ProjectHasNoKeyError(msg)
    return make_key(STORE_ROOT, 'projects', str(target.lock_key), _ORIGINALS, sha256[:2], sha256)


async def place_files(
    target: ProjectRecord, plans: Sequence[KeyPlan]
) -> tuple[dict[str, str], Counter[str]]:
    """Put the bytes of ``plans`` in the target: the source key to the target key of each, and the
    counts (``files_kept``, ``files_exists``, ``files_linked``, ``files_copied``). Idempotent: a
    file already in place counts ``files_exists``. Raises ``RuntimeError`` naming the key when the
    front or the file system cannot place one."""
    placed: dict[str, str] = {}
    counts: Counter[str] = Counter()
    kept = [p for p in plans if p.kind == 'kept']
    if kept:
        if target.lock_key is None:
            msg = f"project '{target.slug}' has no lock_key"
            raise ProjectHasNoKeyError(msg)
        answers = await get_photo_path_client().keep(target.lock_key, [p.source_key for p in kept])
        for plan, answer in zip(kept, answers, strict=True):
            if isinstance(answer, PhotoPathError):
                msg = f'combine could not place {plan.source_key}: {answer.kind}: {answer.detail}'
                raise RuntimeError(msg)
            placed[plan.source_key] = answer.key
            counts['files_kept' if answer.created else 'files_exists'] += 1
    for plan in plans:
        if plan.kind == 'shared':
            placed[plan.source_key] = plan.source_key
        elif plan.path is not None and plan.dest is not None and plan.target_key is not None:
            try:
                result = await asyncio.to_thread(link_or_copy, plan.path, plan.dest)
            except OSError as exc:
                msg = f'combine could not place {plan.source_key}: {exc}'
                raise RuntimeError(msg) from exc
            counts[f'files_{result}'] += 1
            placed[plan.source_key] = plan.target_key
    return placed, counts


__all__ = [
    'COMBINED_DIR',
    'KeyKind',
    'KeyPlan',
    'LinkResult',
    'byte_cost',
    'link_or_copy',
    'original_key',
    'place_files',
    'target_key',
]

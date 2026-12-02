"""The key grammar of a photo: a stored absolute path to its storage key and back.

A photo is a file under a mounted folder, named by a key (the interface of chapter 1, section 2).
:func:`file_key` and :func:`key_path` turn a path into its key and back; :func:`in_bucket` and
:func:`kept_location` say where the bytes of a key live.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from src.clients.storage.roots import RootNotConfiguredError
from src.config.curation_accessors import get_curation_config
from src.config.storage import (
    PROJECT_STATE_ROOT,
    SOURCE_ROOT_NAME,
    store_is_bucket,
    store_local_dir,
)
from src.domain.storage_keys import STORE_ROOT, make_key, parse_key


if TYPE_CHECKING:
    from src.config.curation import CurationConfig

_ORIGINAL = re.compile(
    r'projects/(?P<project>\d+)/originals/(?P<xx>[0-9a-f]{2})/(?P<sha>[0-9a-f]{64})'
)


class UnservablePathError(ValueError):
    """A path or key that fits no root a photo can live under."""


def originals_dir(project_key: int) -> Path | None:
    """``<store dir>/projects/<project key>/originals``; ``None`` when the store has no local directory."""
    store = store_local_dir()
    return None if store is None else store / 'projects' / str(project_key) / 'originals'


def _original_key(path: Path, store: Path) -> str | None:
    try:
        relative = path.relative_to(store.resolve()).as_posix()
    except ValueError:
        return None
    found = _ORIGINAL.fullmatch(relative)
    if found is None or found['sha'][:2] != found['xx']:
        return None
    return f'{STORE_ROOT}/{relative}'


def _named_roots(cfg: CurationConfig) -> list[tuple[str, Path]]:
    """Root names in the order of ``source_root_name``: aliases first, then the others."""
    return [
        *cfg.source_path_aliases.items(),
        (SOURCE_ROOT_NAME, cfg.source_root),
        (PROJECT_STATE_ROOT, cfg.state_dir / 'projects'),
    ]


def file_key(path: str, config: CurationConfig | None = None) -> str:
    """The key of a stored absolute path.

    ``source/<root name>/<relative path>`` for a path under ``source_root`` or an alias;
    ``source/project_state/<relative path>`` for a path under ``<state_dir>/projects``;
    ``store/projects/<key>/originals/<xx>/<sha256>`` for a kept original of any project.
    Raises :class:`UnservablePathError` for any other path (the guard of ``is_servable_image_path``).
    """
    if not path.startswith('/'):
        raise UnservablePathError(f'not an absolute path: {path!r}')
    cfg = config or get_curation_config()
    try:
        candidate = Path(path).resolve()
    except OSError as exc:
        raise UnservablePathError(f'cannot resolve {path!r}: {exc}') from exc
    store = store_local_dir()
    if store is not None and (kept := _original_key(candidate, store)) is not None:
        return kept
    best: tuple[str, Path, Path] | None = None
    for name, root in _named_roots(cfg):
        resolved = root.resolve()
        if candidate.is_relative_to(resolved) and (
            best is None or len(resolved.parts) > len(best[1].parts)
        ):
            best = (name, resolved, candidate.relative_to(resolved))
    if best is None:
        raise UnservablePathError(f'{path!r} is not under a configured photo root')
    name, _, relative = best
    try:
        return make_key('source', name, *relative.parts)
    except ValueError as exc:
        raise UnservablePathError(f'{path!r} has no key: {exc}') from exc


def key_path(key: str) -> Path:
    """The absolute path of a ``source/...`` or ``store/...`` key; the inverse of :func:`file_key`."""
    try:
        parsed = parse_key(key)
    except ValueError as exc:
        raise UnservablePathError(f'not a photo key: {key!r}: {exc}') from exc
    if parsed.root == STORE_ROOT:
        store = store_local_dir()
        if store is None:
            raise RootNotConfiguredError(
                f'{key!r} needs a local store directory: set OP_STORAGE_URL to a file:// URL'
            )
        return store.joinpath(*parsed.parts)
    if parsed.root != 'source' or len(parsed.parts) < 2:
        raise UnservablePathError(f'not a photo key: {key!r}')
    name, *relative = parsed.parts
    cfg = get_curation_config()
    roots = dict(_named_roots(cfg))
    if name not in roots:
        raise UnservablePathError(f'{key!r} names no configured root {name!r}')
    return roots[name].joinpath(*relative)


def in_bucket(key: str) -> bool:
    """Whether ``key`` is an object of a bucket store, which has no file path: a ``store/...`` key while
    ``OP_STORAGE_URL`` is ``s3://...``. A ``source/...`` file is always a folder's.

    Raises:
        ValueError: ``key`` is not a storage key.
    """
    return store_is_bucket() and parse_key(key).root == STORE_ROOT


def kept_location(key: str) -> str:
    """The name of the stored photo ``key`` where a path is wanted (a result, a log, a crop
    request): its absolute path, or, for an object of a bucket store (which has no path), the key
    itself. A reader of the bytes asks the front by the key, never by this name.

    Raises :class:`UnservablePathError` for a value that is not a photo key or names no root."""
    try:
        bucket_object = in_bucket(key)
    except ValueError as exc:
        raise UnservablePathError(f'not a photo key: {key!r}: {exc}') from exc
    return key if bucket_object else str(key_path(key))

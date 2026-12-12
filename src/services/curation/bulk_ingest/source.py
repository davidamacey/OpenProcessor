"""A folder or a manifest a one-shot bulk run (or a preview) reads its image paths from.

Both are paths inside the API container and must lie under a configured source
root (``OP_SOURCE_ROOT`` / ``OP_SOURCE_PATH_ALIASES``), the same rule every ingest
path obeys. Entries are streamed, never materialised, so a million-image source
costs no more memory than a small one. A run does not read them directly: the scan puts them
in the source's queue (``source_scan.py``).

A manifest is a text file: one absolute image path per line, or JSON Lines whose
objects carry a ``path`` and, for a photo that runs fewer tasks than the rest, a ``stages``
object of the stages it skips (``false`` each; the run's batches never mix sets, the queue key
keeps the set). Blank lines and ``#`` comments are skipped. An entry outside the source roots
is not dropped here: it reaches the runner and is reported as a failure with its reason. An entry
the run cannot honour (a ``stages`` that names an unknown stage or turns one on, a ``video``
choice, which only an upload takes) is refused, never run with another set.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import ValidationError

from src.schemas.curation.processing import StageOverride
from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS
from src.services.curation.image_serving import UNSERVABLE_PATH_ERROR, is_servable_image_path


if TYPE_CHECKING:
    from collections.abc import Iterator


class InvalidSourceError(ValueError):
    """The folder or manifest cannot be used; the message says why."""


@dataclass(frozen=True)
class BulkSource:
    kind: Literal['folder', 'manifest']
    path: str
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS


def normalise_extensions(extensions: list[str] | None) -> tuple[str, ...]:
    if not extensions:
        return DEFAULT_EXTENSIONS
    return tuple(sorted({f'.{e.strip().lstrip(".").lower()}' for e in extensions if e.strip()}))


def validate_source(source: BulkSource) -> None:
    """Raise :class:`InvalidSourceError` unless the source exists, is the right
    kind of path and lies under a configured source root."""
    if not is_servable_image_path(source.path):
        raise InvalidSourceError(f'{source.path}: {UNSERVABLE_PATH_ERROR}')
    path = Path(source.path)
    if source.kind == 'folder' and not path.is_dir():
        raise InvalidSourceError(f'{source.path}: not a directory')
    if source.kind == 'folder':
        # A walk lists an unreadable directory as empty, so a run would "complete" with
        # nothing discovered; refuse the unreadable root up front instead.
        try:
            os.scandir(path).close()
        except OSError as exc:
            raise InvalidSourceError(f'{source.path}: not readable ({exc.strerror})') from None
    if source.kind == 'manifest' and not path.is_file():
        raise InvalidSourceError(f'{source.path}: not a file')


@dataclass(frozen=True)
class ManifestEntry:
    """One entry of a manifest: the path, the stages that photo skips (empty: the run's set) and, for an entry the
    run cannot honour, why it is refused (the path is still the line's, for the report)."""

    path: str
    stages: dict[str, bool] = field(default_factory=dict)
    refused: str | None = None


def _line_stages(value: object) -> dict[str, bool]:
    """The skipped stages of a manifest line's ``stages``.

    Raises:
        ValueError: not an object of known stages set to ``false``.
    """
    try:
        stated = StageOverride.model_validate(value).stated()
    except ValidationError as exc:
        msg = f'"stages" is not an object of known stages: {exc.errors()[0]["msg"]}'
        raise ValueError(msg) from None
    if any(wanted is not False for wanted in stated.values()):
        msg = '"stages" holds only the stages the photo skips, set to false'
        raise ValueError(msg)
    return stated


def _manifest_entry(line: str) -> ManifestEntry | None:
    text = line.strip()
    if not text or text.startswith('#'):
        return None
    if not text.startswith('{'):
        return ManifestEntry(text)
    try:
        value = json.loads(text)
    except ValueError:
        return ManifestEntry(text)
    path = value.get('path') if isinstance(value, dict) else None
    if not isinstance(path, str) or not path:
        return None
    if 'video' in value:
        return ManifestEntry(
            path, refused='a video choice is for an upload; a bulk run ingests photos'
        )
    if 'stages' not in value:
        return ManifestEntry(path)
    try:
        return ManifestEntry(path, _line_stages(value['stages']))
    except ValueError as exc:
        return ManifestEntry(path, refused=str(exc))


def iter_manifest_entries(path: Path) -> Iterator[ManifestEntry]:
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            entry = _manifest_entry(line)
            if entry is not None:
                yield entry


def iter_manifest_paths(path: Path) -> Iterator[str]:
    for entry in iter_manifest_entries(path):
        yield entry.path

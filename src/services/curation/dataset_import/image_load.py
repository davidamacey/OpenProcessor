"""Getting one dataset image's file into the project.

An image under a configured source root (or the upload root) is ingested at
its own path. One that is only readable because it sits under the project's
export root (an OpenProcessor export re-imported where it was written) is
first copied under ``<upload_root>/datasets/<source_sha[:16]>/<rel_path>``:
export directories are pruned by retention, so a stored ``image_path`` must
never point into one.
"""

from __future__ import annotations

import asyncio
import shutil
from typing import TYPE_CHECKING

from src.clients import photo_path_keys
from src.services.curation.dataset_import.paths import resolve_ref
from src.services.curation.engine_detect import photo_file_for_key, photo_file_for_path
from src.services.curation.image_serving import is_servable_image_path


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.content_ref import PhotoFile
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.dataset_import.scan import ScanEntry

MAX_IMAGE_BYTES = 256 * 1024**2


class ImageLoadError(Exception):
    """The image cannot be read, is too large, or its path is not allowed."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def stored_path(ctx: ImportContext, entry: ScanEntry) -> Path:
    """The path the images doc will carry for ``entry``."""
    resolved = entry.abs_image_path.resolve()
    if is_servable_image_path(str(resolved)):
        return resolved
    dest_root = ctx.upload_root / 'datasets' / ctx.source_sha[:16]
    dest = resolve_ref(dest_root, entry.rel_path)
    if dest is None:
        raise ImageLoadError('image_path_not_servable', f'{entry.rel_path}: unsafe destination')
    return dest


def _copy_into_place(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'.{dest.name}.tmp')
    shutil.copyfile(source, tmp)
    tmp.replace(dest)


async def load_photo(ctx: ImportContext, entry: ScanEntry) -> tuple[PhotoFile, str]:
    """``(photo, name)``: the Rust front's description of the stored file (its key and hashes) and
    the name the images doc carries (its path, or the key of a bucket object); copies an
    export-root image into the upload root the first time. An entry resolved to a stored original
    (``stored_key``) is read by that key. No byte of the picture is read here. Raises
    :class:`ImageLoadError`."""
    if entry.stored_key is not None:
        stored = await photo_file_for_key(entry.stored_key)
        if stored is None:
            raise ImageLoadError('image_unreadable', f'{entry.rel_path}: the stored photo is gone')
        return stored, photo_path_keys.kept_location(entry.stored_key)
    source = entry.abs_image_path.resolve()
    dest = stored_path(ctx, entry)
    try:
        if (await asyncio.to_thread(source.stat)).st_size > MAX_IMAGE_BYTES:
            raise ImageLoadError('image_unreadable', f'{entry.rel_path}: over the image size cap')
        if dest != source and not dest.exists():
            await asyncio.to_thread(_copy_into_place, source, dest)
    except OSError as exc:
        raise ImageLoadError('image_unreadable', f'{entry.rel_path}: {exc}') from exc
    photo = await photo_file_for_path(str(dest))
    if photo is None:
        raise ImageLoadError('image_unreadable', f'{entry.rel_path}: the file cannot be read')
    return photo, str(dest)


__all__ = ['MAX_IMAGE_BYTES', 'ImageLoadError', 'load_photo', 'stored_path']
